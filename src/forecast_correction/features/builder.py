"""Point-in-time features and labels (issue #5). See README.md for the full schema.

One sample is one station at one issue time ``t`` (a whole UTC hour). It only sees records that
existed at ``t``:

- **MEPS run:** the newest run on disk with ``available_time <= t``, so a missing run falls back to
  the previous one, and live mode picks the same run as replay.
- **Observations:** up to ``t - OBS_DELAY``. SMHI publishes an hour 15-40 min after it ends.

Labels are ``observed - forecast`` at ``t + h``, with the forecast from the selected run. Gaps are
never filled: they stay null in the table and NaN in the sequence. All datetimes are UTC-aware.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from forecast_correction.data.meps import MAX_LEAD
from forecast_correction.features.sources import (
    OBS_VARS,
    Sources,
    load_grids,
    load_meps,
    load_observations,
    load_positions,
)

HORIZONS = (1, 6, 12, 24)  # hours after the issue time
TARGET_VARS = ("t2m", "precip")
LABELS = tuple(f"err_{v}_{h}h" for v in TARGET_VARS for h in HORIZONS)  # every model's output order

OBS_DELAY_H = 1  # newest usable observation at issue time t is t - OBS_DELAY_H hours
OBS_DELAY = timedelta(hours=OBS_DELAY_H)
HISTORY_HOURS = 24
LAGS = range(OBS_DELAY_H, OBS_DELAY_H + HISTORY_HOURS)  # history hours before t: 1 ... 24

MEPS_VARS = ("t2m", "precip", "precip_3x3", "rh", "mslp", "wind_u", "wind_v", "cloud", "sw")
MEPS_NEIGHBOUR_VARS = ("t2m", "precip")  # also at target -1 h and +1 h, for timing errors

# Sequence channels; the time axis runs oldest (t - LAGS[-1] h) to newest (t - OBS_DELAY_H h).
SEQ_CHANNELS = (
    *(f"obs_{v}" for v in OBS_VARS),
    *(f"meps_{v}" for v in MEPS_VARS),
    "meps_lead",  # lead of the run that supplied that hour's MEPS values
    "hour_sin",
    "hour_cos",
)

KEY_COLUMNS = ("station_id", "issue_time", "run_time", "grid", *(f"target_time_{h}h" for h in HORIZONS))


@dataclass
class Features:
    """Row i of ``table`` and ``seq[i]`` are the same sample.

    table: keys, tabular features, raw forecasts ``fc_*`` and, unless built live, the 8 ``LABELS`` last.
    seq:   float32 (n, HISTORY_HOURS, len(SEQ_CHANNELS)), NaN where missing.
    """

    table: pl.DataFrame
    seq: np.ndarray

    @property
    def mask(self) -> np.ndarray:
        return ~np.isnan(self.seq)

    def save(self, stem: Path) -> None:
        """``{stem}.parquet`` (table) and ``{stem}_seq.parquet`` (the sample keys, then one column per
        sequence channel)."""
        stem.parent.mkdir(parents=True, exist_ok=True)
        self.table.write_parquet(f"{stem}.parquet")
        channels = [pl.Series(c, self.seq[:, :, i]) for i, c in enumerate(SEQ_CHANNELS)]
        self.table.select("station_id", "issue_time").hstack(channels).write_parquet(f"{stem}_seq.parquet")

    @classmethod
    def load(cls, stem: Path) -> Features:
        seq = pl.read_parquet(f"{stem}_seq.parquet", columns=list(SEQ_CHANNELS))
        return cls(pl.read_parquet(f"{stem}.parquet"), np.stack([seq[c].to_numpy() for c in SEQ_CHANNELS], axis=-1))


def tabular_feature_columns(table: pl.DataFrame) -> list[str]:
    """Model inputs: every column except keys and labels."""
    return [c for c in table.columns if c not in {*KEY_COLUMNS, *LABELS}]


def mask_labels_after(table: pl.DataFrame, cutoff: datetime) -> pl.DataFrame:
    """Null each label whose target time is after ``cutoff``, so training up to a split boundary
    never sees outcomes from beyond it."""
    return table.with_columns(
        pl.when(pl.col(f"target_time_{h}h") <= cutoff).then(pl.col(f"err_{v}_{h}h")).alias(f"err_{v}_{h}h")
        for v in TARGET_VARS
        for h in HORIZONS
    )


def build(
    sources: Sources,
    issue_times: Iterable[datetime],
    station_ids: Sequence[int] | None = None,
    *,
    with_targets: bool = True,
) -> Features:
    """Features for every station x issue time that has an available MEPS run; labels unless
    ``with_targets`` is False (live mode, identical features)."""
    rows = _samples(sources, issue_times, station_ids)
    seq = _history(rows, sources.obs, sources.meps)
    table = rows.hstack(_from_history(seq))
    table = _forecasts(table, sources.meps)
    table = _station_and_time(table, sources)
    if with_targets:
        table = _labels(table, sources.obs)
    assert table.height == seq.shape[0], "a join duplicated rows; table and seq would misalign"
    return Features(table.sort("row").drop("row"), seq)


def load_sources(start: datetime, end: datetime) -> Sources:
    """Every record that issue times in [start, end] can use: observation history before ``start``,
    outcomes up to the last target after ``end``, and runs old enough to cover the history hours."""
    oldest_hour = start - timedelta(hours=LAGS[-1])
    return Sources(
        obs=load_observations(oldest_hour, end + timedelta(hours=max(HORIZONS))),
        meps=load_meps(oldest_hour - timedelta(hours=MAX_LEAD), end),
        positions=load_positions(),
        grids=load_grids(),
    )


def build_range(start: datetime, end: datetime, station_ids: Sequence[int] | None = None) -> Features:
    """Historical replay: every hour in [start, end], with labels."""
    issue_times = pl.datetime_range(start, end, "1h", eager=True, time_zone="UTC")
    return build(load_sources(start, end), issue_times, station_ids)


def build_live(issue_time: datetime | None = None, station_ids: Sequence[int] | None = None) -> Features:
    """Live mode: features for the current (or given) hour, without labels."""
    t = (issue_time or datetime.now(UTC)).replace(minute=0, second=0, microsecond=0)
    return build(load_sources(t, t), [t], station_ids, with_targets=False)


# --- steps of build() -------------------------------------------------------------------------


def _hours(delta: pl.Expr) -> pl.Expr:
    return (delta.dt.total_minutes() // 60).cast(pl.Int16)


def _cyclic(expr: pl.Expr, period: float, name: str) -> list[pl.Expr]:
    angle = expr.cast(pl.Float64) * (2 * math.pi / period)
    return [angle.sin().cast(pl.Float32).alias(f"{name}_sin"), angle.cos().cast(pl.Float32).alias(f"{name}_cos")]


def _samples(sources: Sources, issue_times: Iterable[datetime], station_ids: Sequence[int] | None) -> pl.DataFrame:
    """One row per station x issue time, with the newest run available at the issue time."""
    issues = pl.DataFrame({"issue_time": list(issue_times)}, schema={"issue_time": pl.Datetime("us", "UTC")})
    if (issues["issue_time"].dt.truncate("1h") != issues["issue_time"]).any():
        raise ValueError("issue times must be whole hours")
    runs = sources.meps.select("run_time", "available_time", "grid").unique().sort("available_time")
    stations = sources.positions.select("station_id").unique()
    if station_ids is not None:
        stations = stations.filter(pl.col("station_id").is_in(station_ids))
    return (
        issues.unique()
        .sort("issue_time")
        .join_asof(runs, left_on="issue_time", right_on="available_time", strategy="backward")
        # no run, or one too old to forecast t + 1 h (so a sample never depends on how far back runs were loaded)
        .filter(pl.col("issue_time") - pl.col("run_time") < timedelta(hours=MAX_LEAD))
        .drop("available_time")
        .join(stations, how="cross")
        .sort("issue_time", "station_id")
        .with_row_index("row")
        .with_columns(run_age_h=_hours(pl.col("issue_time") - pl.col("run_time")))
    )


def _history(rows: pl.DataFrame, obs: pl.DataFrame, meps: pl.DataFrame) -> np.ndarray:
    """The (n, HISTORY_HOURS, channels) sequence of observations and MEPS before each issue time.

    MEPS for a past hour comes from the newest run that was available at t and has lead >= 1 at
    that hour (lead 0 has no precip/sw): run_time <= min(hour - 1 h, selected run).
    """
    runs = meps.select(pl.col("run_time").alias("hist_run")).unique().sort("hist_run")
    hours = (  # per issue time, not per station: which run supplies each history hour
        rows.select("issue_time", "run_time")
        .unique()
        .join(pl.DataFrame({"k": list(reversed(LAGS))}), how="cross")  # oldest first
        .with_columns(time=pl.col("issue_time") - pl.duration(hours=pl.col("k")))
        .with_columns(newest_run=pl.min_horizontal(pl.col("time") - timedelta(hours=1), pl.col("run_time")))
        .sort("newest_run")
        .join_asof(runs, left_on="newest_run", right_on="hist_run", strategy="backward")
        .select("issue_time", "k", "time", "hist_run")
    )
    meps_by_hour = meps.select(
        pl.col("run_time").alias("hist_run"),
        "station_id",
        pl.col("valid_time").alias("time"),
        *(pl.col(v).alias(f"meps_{v}") for v in MEPS_VARS),
    )
    hist = (
        rows.select("row", "station_id", "issue_time")
        .join(hours, on="issue_time")
        .join(obs.rename({v: f"obs_{v}" for v in OBS_VARS}), on=["station_id", "time"], how="left")
        .join(meps_by_hour, on=["hist_run", "station_id", "time"], how="left")
        .with_columns(
            meps_lead=pl.when(pl.col("meps_t2m").is_not_null()).then(_hours(pl.col("time") - pl.col("hist_run"))),
            *_cyclic(pl.col("time").dt.hour(), 24, "hour"),
        )
        .sort("row", "k", descending=[False, True])
    )
    assert hist.height == rows.height * HISTORY_HOURS
    seq = hist.select(pl.col(c).cast(pl.Float32) for c in SEQ_CHANNELS).to_numpy()
    return np.ascontiguousarray(seq.reshape(rows.height, HISTORY_HOURS, len(SEQ_CHANNELS)))


def _from_history(seq: np.ndarray) -> pl.DataFrame:
    """Tabular columns taken from the sequence: obs_{var}_lag{k} = the hour t - k h, and
    cur_err_{var} = observed - MEPS at the newest observed hour (from the selected run)."""
    newest_first = seq[:, ::-1]
    channel = SEQ_CHANNELS.index
    lags = {f"obs_{v}_lag{k}": newest_first[:, i, channel(f"obs_{v}")] for v in OBS_VARS for i, k in enumerate(LAGS)}
    cur_err = {f"cur_err_{v}": seq[:, -1, channel(f"obs_{v}")] - seq[:, -1, channel(f"meps_{v}")] for v in TARGET_VARS}
    return pl.DataFrame(lags | cur_err).fill_nan(None)


def _forecast_at(table: pl.DataFrame, meps: pl.DataFrame, time: pl.Expr, names: dict[str, str]) -> pl.DataFrame:
    """Join the selected run's forecast for ``time``, renaming variable -> column per ``names``.
    Leads beyond the stored 48 h are not in the files and come out null."""
    fc = meps.select(
        "run_time", "station_id", pl.col("valid_time").alias("_time"), *(pl.col(v).alias(c) for v, c in names.items())
    )
    return table.with_columns(_time=time).join(fc, on=["run_time", "station_id", "_time"], how="left").drop("_time")


def _forecasts(table: pl.DataFrame, meps: pl.DataFrame) -> pl.DataFrame:
    """The selected run's forecasts at each target hour."""
    for h in HORIZONS:
        target = pl.col("issue_time") + pl.duration(hours=h)
        table = table.with_columns(
            target.alias(f"target_time_{h}h"),
            _hours(target - pl.col("run_time")).alias(f"lead_{h}h"),
            *_cyclic(target.dt.hour(), 24, f"target_hour_{h}h"),
        )
        table = _forecast_at(table, meps, target, {v: f"fc_{v}_{h}h" for v in MEPS_VARS})
        for offset, tag in ((-1, "m1"), (1, "p1")):
            names = {v: f"fc_{v}_{h}h_{tag}" for v in MEPS_NEIGHBOUR_VARS}
            table = _forecast_at(table, meps, target + pl.duration(hours=offset), names)
    return table


def _station_and_time(table: pl.DataFrame, sources: Sources) -> pl.DataFrame:
    """Station position valid at t, the run's grid-cell elevation, and cyclical time of t."""
    positions = sources.positions.select("station_id", "from", "lat", "lon", "elevation").sort("from")
    return (
        table.sort("issue_time")
        .join_asof(positions, left_on="issue_time", right_on="from", by="station_id", check_sortedness=False)
        .drop("from")
        .join(sources.grids, on=["grid", "station_id"], how="left")
        .with_columns(
            elev_diff=(pl.col("cell_elevation") - pl.col("elevation")).cast(pl.Float32),
            *_cyclic(pl.col("issue_time").dt.hour(), 24, "hour"),
            *_cyclic(pl.col("issue_time").dt.ordinal_day() - 1, 365.25, "doy"),
        )
    )


def _labels(table: pl.DataFrame, obs: pl.DataFrame) -> pl.DataFrame:
    """err_{var}_{h}h = observed - selected run's forecast at t + h."""
    for h in HORIZONS:
        observed = obs.select(
            "station_id",
            pl.col("time").alias(f"target_time_{h}h"),
            *(pl.col(v).alias(f"_obs_{v}") for v in TARGET_VARS),
        )
        table = (
            table.join(observed, on=["station_id", f"target_time_{h}h"], how="left")
            .with_columns((pl.col(f"_obs_{v}") - pl.col(f"fc_{v}_{h}h")).alias(f"err_{v}_{h}h") for v in TARGET_VARS)
            .drop(*(f"_obs_{v}" for v in TARGET_VARS))
        )
    return table.select(pl.exclude(LABELS), *LABELS)  # labels last, in LABELS order
