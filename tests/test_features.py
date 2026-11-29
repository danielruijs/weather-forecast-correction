"""Feature builder tests. Synthetic data pins down the point-in-time rules; the real-data tests run
when data/raw holds MEPS 2025-05 (see src/forecast_correction/data/README.md)."""

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from forecast_correction.data.meps import RUNS_DIR
from forecast_correction.features.builder import (
    LABELS,
    OBS_DELAY,
    SEQ_CHANNELS,
    Features,
    build,
    build_live,
    build_range,
    load_sources,
    mask_labels_after,
)
from forecast_correction.features.sources import OBS_VARS, Sources, wind_uv

H = timedelta(hours=1)
T0 = datetime(2025, 5, 10, tzinfo=UTC)
FIRST_RUN = T0 - 72 * H


def synthetic(skip_runs: tuple[datetime, ...] = ()) -> Sources:
    """Station 1 only. Observed t2m = hours since T0, so each lag is recognisable; MEPS t2m =
    100 * (hours since T0 of the run) + lead, so the run and lead behind each value are too."""
    times = pl.datetime_range(T0 - 48 * H, T0 + 144 * H, "1h", eager=True, time_zone="UTC")
    obs = pl.DataFrame({"station_id": 1, "time": times}).with_columns(
        t2m=((pl.col("time") - T0).dt.total_hours()).cast(pl.Float32),
        precip=pl.lit(0.5, pl.Float32),
        rh=pl.lit(80.0, pl.Float32),
        mslp=pl.lit(None, pl.Float32),  # a variable this station lacks
        wind_u=pl.lit(1.0, pl.Float32),
        wind_v=pl.lit(0.0, pl.Float32),
    )
    runs = [
        r for r in pl.datetime_range(FIRST_RUN, T0 + 96 * H, "6h", eager=True, time_zone="UTC") if r not in skip_runs
    ]
    meps = (
        pl.DataFrame({"run_time": runs, "station_id": 1})
        .join(pl.DataFrame({"lead": range(49)}), how="cross")
        .with_columns(
            available_time=pl.col("run_time") + 3 * H,
            grid=pl.lit("g"),
            valid_time=pl.col("run_time") + pl.duration(hours=pl.col("lead")),
            t2m=(100 * (pl.col("run_time") - T0).dt.total_hours() + pl.col("lead")).cast(pl.Float32),
            **{v: pl.when(pl.col("lead") > 0).then(0.2).cast(pl.Float32) for v in ("precip", "precip_3x3", "sw")},
            **{v: pl.lit(1.0, pl.Float32) for v in ("rh", "mslp", "wind_u", "wind_v", "cloud")},
        )
    )
    positions = pl.DataFrame({"station_id": [1], "from": [FIRST_RUN], "lat": 59.0, "lon": 18.0, "elevation": 40.0})
    grids = pl.DataFrame({"station_id": [1], "cell_elevation": [30.0], "grid": ["g"]})
    return Sources(obs.select("station_id", "time", *OBS_VARS), meps, positions, grids)


def truncate(src: Sources, t: datetime) -> Sources:
    """What a live system has on disk at issue time t."""
    obs = src.obs.filter(pl.col("time") <= t - OBS_DELAY)
    return Sources(obs, src.meps.filter(pl.col("available_time") <= t), src.positions, src.grids)


def assert_same_features(a: Features, b: Features) -> None:
    features = [c for c in a.table.columns if c not in LABELS]
    assert a.table.select(features).equals(b.table.select(features), null_equal=True)
    np.testing.assert_array_equal(a.seq, b.seq)


def row_at(src: Sources, t: datetime) -> dict:
    return build(src, [t]).table.row(0, named=True)


def test_run_selection():
    # plan §5: at 14:00 the 06Z run (published 09:00) is newest; 12Z arrives at 15:00
    row = row_at(synthetic(), T0 + 14 * H)
    assert (row["run_time"], row["run_age_h"]) == (T0 + 6 * H, 8)
    assert [row[f"lead_{h}h"] for h in (1, 6, 12, 24)] == [9, 14, 20, 32]
    assert row_at(synthetic(), T0 + 15 * H)["run_time"] == T0 + 12 * H
    # a missing run falls back to the previous one; leads past the stored 48 h are null
    assert row_at(synthetic(skip_runs=(T0 + 12 * H,)), T0 + 16 * H)["run_time"] == T0 + 6 * H
    row = row_at(synthetic(skip_runs=tuple(T0 + h * H for h in (0, 6, 12, 18))), T0 + 21 * H)
    assert (row["run_time"], row["lead_24h"]) == (T0 - 6 * H, 51)
    assert row["fc_t2m_24h"] is None and row["err_t2m_24h"] is None


def test_history():
    src = synthetic()
    t = T0 + 14 * H
    src.obs = src.obs.filter(pl.col("time") != t - 3 * H)  # a gap
    f = build(src, [t])
    row = f.table.row(0, named=True)
    assert (row["obs_t2m_lag1"], row["obs_t2m_lag2"], row["obs_t2m_lag3"], row["obs_t2m_lag4"]) == (13, 12, None, 10)
    assert row["obs_mslp_lag1"] is None

    obs_t2m = f.seq[0, :, SEQ_CHANNELS.index("obs_t2m")]
    expected = np.arange(-10, 14, dtype=np.float32)  # t-24 h ... t-1 h, oldest first
    expected[-3] = np.nan
    np.testing.assert_array_equal(obs_t2m, expected)
    # past MEPS: lead >= 1 everywhere; the selected 06Z run covers 07:00-13:00
    lead = f.seq[0, :, SEQ_CHANNELS.index("meps_lead")]
    assert (lead >= 1).all()
    np.testing.assert_array_equal(lead[-7:], np.arange(1, 8))
    assert f.seq[0, -1, SEQ_CHANNELS.index("meps_t2m")] == 100 * 6 + 7


def test_labels_and_current_error():
    t = T0 + 14 * H
    table = build(synthetic(), [t]).table
    row = table.row(0, named=True)
    for h, lead in zip((1, 6, 12, 24), (9, 14, 20, 32)):
        assert row[f"err_t2m_{h}h"] == (14 + h) - (100 * 6 + lead)
        assert row[f"err_precip_{h}h"] == pytest.approx(0.5 - 0.2)
    assert row["cur_err_t2m"] == 13 - (100 * 6 + 7)
    assert table.columns[-8:] == list(LABELS)
    assert not set(LABELS) & set(build(synthetic(), [t], with_targets=False).table.columns)

    masked = mask_labels_after(table, cutoff=t + 6 * H).row(0, named=True)
    assert masked["err_t2m_6h"] is not None and masked["err_t2m_12h"] is None


@pytest.mark.parametrize("hour", [2, 9, 14])  # 06Z is missing, so 09-14 fall back to 00Z
def test_replay_equals_live(hour):
    src = synthetic(skip_runs=(T0 + 6 * H,))
    t = T0 + hour * H
    assert_same_features(build(src, [t], with_targets=False), build(truncate(src, t), [t], with_targets=False))


def test_wind_calm_and_north():
    out = pl.DataFrame({"s": [0.0, 5.0, 5.0, 5.0], "d": [0.0, 360.0, 90.0, 0.0]}).select(
        wind_uv(pl.col("s"), pl.col("d"))
    )
    np.testing.assert_allclose(out.to_numpy(), [[0, 0], [0, -5], [-5, 0], [0, 0]], atol=1e-5)


# --- real data ----------------------------------------------------------------------------------

REAL_T = datetime(2025, 5, 14, 14, tzinfo=UTC)
needs_data = pytest.mark.skipif(not (RUNS_DIR / "2025/05").exists(), reason="needs data/raw with MEPS 2025-05")


@needs_data
def test_real_hand_worked_example():
    """Stockholm, numbers read by hand from the raw parquet files."""
    src = load_sources(REAL_T - 24 * H, REAL_T)
    row = build(src, [REAL_T], [98230]).table.row(0, named=True)
    assert row["run_time"] == datetime(2025, 5, 14, 6, tzinfo=UTC)
    assert row["obs_t2m_lag1"] == pytest.approx(11.6)  # 13:00
    assert row["fc_t2m_1h"] == pytest.approx(10.1229, abs=1e-3)  # lead 9
    assert row["err_t2m_1h"] == pytest.approx(9.7 - 10.1229, abs=1e-3)
    assert row["err_t2m_24h"] == pytest.approx(13.8 - 14.0234, abs=1e-3)
    assert row["err_precip_12h"] == pytest.approx(0.3 - 0.1260, abs=1e-3)
    assert row["elev_diff"] == pytest.approx(21.937 - 43.133, abs=1e-3)
    assert row["obs_wind_u_lag1"] is None  # no wind sensor
    # 2025-05-13 12Z is missing from the archive
    missing = build(src, [datetime(2025, 5, 13, 16, tzinfo=UTC)], [98230]).table
    assert missing["run_time"][0] == datetime(2025, 5, 13, 6, tzinfo=UTC)


@needs_data
def test_real_live_equals_replay():
    stations = [98230, 188790]
    live = build_live(REAL_T, stations)
    replay = build_range(REAL_T - 2 * H, REAL_T + 2 * H, stations)
    at_t = (replay.table["issue_time"] == REAL_T).to_numpy()
    assert_same_features(live, Features(replay.table.filter(at_t), replay.seq[at_t]))
    src = load_sources(REAL_T, REAL_T)
    assert_same_features(
        build(src, [REAL_T], stations, with_targets=False),
        build(truncate(src, REAL_T), [REAL_T], stations, with_targets=False),
    )
