"""Shared training flow (#23) and baselines (#6). Model fits on synthetic data are in
test_model_fits.py (marked ``fit``)."""

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from forecast_correction.features.builder import LABELS, Features
from forecast_correction.models.base import load_model, make_model
from forecast_correction.models.baselines import RollingBias
from forecast_correction.models.data import (
    EXAMPLE_STEM,
    PLAN_SPLITS,
    Splits,
    concat,
    load_features,
    select,
    subset,
)
from forecast_correction.models.predictions import (
    PREDICTION_SCHEMA,
    metrics,
    to_predictions,
)

H = timedelta(hours=1)
D = timedelta(days=1)


# --- splits -----------------------------------------------------------------------------------


def test_plan_splits_match_plan_section_6():
    assert PLAN_SPLITS.bounds("train") == (None, datetime(2023, 11, 23, tzinfo=UTC))
    assert PLAN_SPLITS.bounds("val") == (datetime(2023, 11, 23, tzinfo=UTC), datetime(2024, 11, 23, tzinfo=UTC))
    assert PLAN_SPLITS.bounds("test") == (datetime(2025, 11, 23, tzinfo=UTC), datetime(2026, 11, 23, tzinfo=UTC))
    assert Splits.from_json(PLAN_SPLITS.to_json()) == PLAN_SPLITS


def test_select_is_chronological_and_masks_labels_past_the_split(fake_features):
    f = fake_features(n_stations=2, days=10)
    t0 = f.table["issue_time"].min()
    splits = Splits(train_end=t0 + 6 * D, val_end=t0 + 8 * D, cal_end=t0 + 9 * D, test_end=t0 + 10 * D)
    parts = {name: select(f, splits, name) for name in ("train", "val", "cal", "test")}
    assert sum(p.table.height for p in parts.values()) == f.table.height
    train = parts["train"].table
    assert train["issue_time"].max() < splits.train_end <= parts["val"].table["issue_time"].min()
    # last training issue hour: +1 h target is at the boundary → masked; earlier hours keep shorter horizons
    last = train.filter(pl.col("issue_time") == splits.train_end - H)
    assert last.select(pl.col(LABELS).is_null().all()).row(0) == (True,) * 8
    h12 = train.filter(pl.col("issue_time") == splits.train_end - 13 * H)
    assert h12["err_t2m_12h"].is_not_null().all() and h12["err_t2m_24h"].is_null().all()
    # rows and sequences stay aligned
    keep = (f.table["issue_time"] < splits.train_end).to_numpy()
    np.testing.assert_array_equal(parts["train"].seq, f.seq[keep])


def test_pilot_splits_are_consecutive_day_blocks():
    first = datetime(2025, 3, 1, tzinfo=UTC)
    s = Splits.chronological(first, first + 30 * D - H, (0.6, 0.2, 0.1, 0.1))
    assert (s.start, s.train_end, s.val_end, s.cal_end, s.test_end) == (
        first,
        first + 18 * D,
        first + 24 * D,
        first + 27 * D,
        first + 30 * D,
    )


def test_load_and_subset_keep_seq_aligned():
    f = load_features([EXAMPLE_STEM], station_ids=[98230])
    assert f.table["station_id"].unique().to_list() == [98230]
    assert f.table.height == f.seq.shape[0] == 24
    both = concat([f, subset(f, np.arange(24) < 5)])
    assert both.table.height == both.seq.shape[0] == 29


# --- prediction format and metrics ------------------------------------------------------------


def test_prediction_rows_on_the_hand_worked_example():
    f = Features.load(EXAMPLE_STEM)
    pred = np.zeros((f.table.height, 8), np.float32)
    pred[:, 4] = -1.0  # err_precip_1h: corrected precipitation clips at 0
    rows = to_predictions(f, pred, "raw")
    assert rows.schema == pl.Schema(PREDICTION_SCHEMA)
    assert rows.height == 8 * f.table.height
    # README worked example: Stockholm, t = 2025-05-14 14:00, +6 h: fc 6.70, obs 5.4, err −1.30
    r = rows.filter(
        (pl.col("station_id") == 98230)
        & (pl.col("issue_time") == datetime(2025, 5, 14, 14, tzinfo=UTC))
        & (pl.col("variable") == "t2m")
        & (pl.col("horizon_h") == 6)
    ).row(0, named=True)
    assert r["target_time"] == datetime(2025, 5, 14, 20, tzinfo=UTC)
    assert r["forecast"] == pytest.approx(6.70, abs=0.01)
    assert r["err"] == pytest.approx(-1.30, abs=0.01)
    assert r["observed"] == pytest.approx(5.4, abs=0.01)
    assert r["corrected"] == r["forecast"]
    assert rows.filter((pl.col("variable") == "precip") & (pl.col("horizon_h") == 1))["corrected"].min() >= 0


def test_metrics_of_raw_meps_have_zero_skill():
    f = Features.load(EXAMPLE_STEM)
    m = metrics(to_predictions(f, make_model("raw").predict(f), "raw"))
    assert m.height == 8
    assert np.allclose(m["mae"], m["mae_raw"]) and np.allclose(m["skill"].fill_nan(0), 0)
    assert m.filter(pl.col("variable") == "t2m")["hit_rate"].is_null().all()
    assert m.filter(pl.col("variable") == "precip")["hit_rate"].is_not_null().all()


def test_live_rows_have_no_labels():
    f = Features.load(EXAMPLE_STEM)
    live = Features(f.table.drop(LABELS), f.seq)
    rows = to_predictions(live, np.zeros((live.table.height, 8)), "raw")
    assert rows["err"].is_null().all() and rows["observed"].is_null().all()


# --- rolling bias -----------------------------------------------------------------------------

T = datetime(2025, 6, 1, tzinfo=UTC)  # the issue time we predict


def _label_rows(values: dict[tuple[str, datetime], float]) -> pl.DataFrame:
    """One station, sparse rows, only the given labels known."""
    times = sorted({t for _, t in values} | {T})
    rows = []
    for t in times:
        row = {"station_id": 1, "issue_time": t} | dict.fromkeys(LABELS)
        for (label, tt), v in values.items():
            if tt == t:
                row[label] = v
        rows.append(row)
    schema = {"station_id": pl.Int64, "issue_time": pl.Datetime("us", "UTC")} | dict.fromkeys(LABELS, pl.Float32)
    return pl.DataFrame(rows, schema=schema)


def test_rolling_bias_hand_worked_example():
    table = _label_rows(
        {
            # +1 h: same hour on days -1, -2, -3 and exactly 30 days back; 31 days back is outside
            ("err_t2m_1h", T - 1 * D): 1.0,
            ("err_t2m_1h", T - 2 * D): 2.0,
            ("err_t2m_1h", T - 3 * D): 6.0,
            ("err_t2m_1h", T - 30 * D): 7.0,
            ("err_t2m_1h", T - 31 * D): 1000.0,
            ("err_t2m_1h", T - H): 100.0,  # other hour of day: ignored while same-hour values exist
            # +24 h: yesterday's outcome is observed at T and published at T + 1 h → not yet known
            ("err_t2m_24h", T - 1 * D): 50.0,
            ("err_t2m_24h", T - 2 * D): 4.0,
            ("err_t2m_24h", T - 3 * D): 8.0,
            # +6 h: no same-hour value → fallback to all hours; u = T-7h is known (u+6h+1h = T), T-6h is not
            ("err_t2m_6h", T - 7 * H): 3.0,
            ("err_t2m_6h", T - 6 * H): 99.0,
            # T itself (the predicted row) is never its own history
            ("err_precip_1h", T): 5.0,
        }
    )
    pred, source = RollingBias().explain(table)
    row = table["issue_time"].to_list().index(T)
    got = dict(zip(LABELS, pred[row]))
    src = dict(zip(LABELS, source[row]))
    assert got["err_t2m_1h"] == pytest.approx((1 + 2 + 6 + 7) / 4) and src["err_t2m_1h"] == 2
    assert got["err_t2m_24h"] == pytest.approx((4 + 8) / 2) and src["err_t2m_24h"] == 2
    assert got["err_t2m_6h"] == pytest.approx(3.0) and src["err_t2m_6h"] == 1
    assert got["err_t2m_12h"] == 0 and src["err_t2m_12h"] == 0
    assert got["err_precip_1h"] == 0 and src["err_precip_1h"] == 0


def test_rolling_bias_ignores_outcomes_unknown_at_issue_time(fake_features):
    f = fake_features(n_stations=2, days=8)
    model = RollingBias()
    base = model.predict(f)
    # change every label whose outcome is not yet published at the last issue time
    t_last = f.table["issue_time"].max()
    changed = f.table.with_columns(
        pl.when(pl.col(f"target_time_{h}h") + H > t_last).then(pl.col(f"err_{v}_{h}h") + 100).otherwise(pl.col(f"err_{v}_{h}h"))
        for v in ("t2m", "precip")
        for h in (1, 6, 12, 24)
    )
    after = model.predict(Features(changed, f.seq))
    last = (f.table["issue_time"] == t_last).to_numpy()
    np.testing.assert_allclose(after[last], base[last])


def test_rolling_bias_history_carries_into_the_next_split(fake_features, tmp_path):
    f = fake_features(n_stations=2, days=40)
    t0 = f.table["issue_time"].min()
    splits = Splits(train_end=t0 + 35 * D, val_end=t0 + 40 * D)
    train, val = select(f, splits, "train"), select(f, splits, "val")
    model = make_model("rolling_bias")
    model.fit(train, val)
    model.save(tmp_path / "rb")
    reloaded = load_model(tmp_path / "rb")
    np.testing.assert_allclose(reloaded.predict(val), model.predict(val))
    # with history, the first validation hour already has same-hour estimates
    _, source = reloaded.explain(val.table)
    assert (source[: 2, 0] == 2).all()
    # equals predicting on the concatenated train + val rows (labels masked at the train cutoff)
    full = RollingBias().predict(concat([train, val]))[train.table.height :]
    np.testing.assert_allclose(model.predict(val), full, atol=1e-5)


def test_last_error_repeats_the_newest_temperature_error(fake_features):
    f = fake_features(n_stations=2, days=2)
    err = pl.Series("cur_err_t2m", [None, *[2.5] * (f.table.height - 1)], pl.Float32)
    pred = make_model("last_error").predict(Features(f.table.with_columns(err), f.seq))
    assert pred.shape == (f.table.height, len(LABELS)) and (pred[0] == 0).all()  # no observation → raw MEPS
    assert (pred[1:, :4] == 2.5).all() and (pred[:, 4:] == 0).all()  # LABELS: 4 x t2m, then 4 x precip


# --- TabPFN contexts (no weights needed) ------------------------------------------------------


def test_tabpfn_contexts_are_per_station_and_most_recent(fake_features, tmp_path):
    from forecast_correction.models.tabpfn_station import TabPFNStation

    f = fake_features(n_stations=2, days=5)
    model = TabPFNStation(max_context=10)
    info = model.fit(f)
    ctx = model.context(1001, "err_t2m_1h")
    assert ctx.height == 10 and (ctx["station_id"] == 1001).all()
    assert ctx["issue_time"].max() == f.table["issue_time"].max()  # newest rows kept
    assert ctx["issue_time"].is_sorted()
    refs = {(r["station_id"], r["label"]): r for r in info["contexts"]}
    assert len(refs) == 2 * 8 and refs[(1000, "err_precip_24h")]["rows"] == 10
    model.save(tmp_path / "tp")
    reloaded = load_model(tmp_path / "tp")
    assert reloaded.context(1001, "err_t2m_1h").equals(ctx)


# --- CLI --------------------------------------------------------------------------------------


def test_cli_fit_and_predict_baselines_on_the_example(tmp_path):
    import json
    import subprocess
    import sys

    def run(*args):
        out = subprocess.run([sys.executable, "-m", "forecast_correction.models", *args], capture_output=True, text=True, check=False)
        assert out.returncode == 0, out.stderr
        return out.stdout

    for name in ("raw", "last_error", "rolling_bias"):
        run_dir = run("fit", name, "--example", "--out", str(tmp_path), "--run-id", "r1").strip().splitlines()[-1]
        record = json.loads((tmp_path / name / "r1" / "run.json").read_text())
        assert record["data"]["args"]["splits"] == "pilot" and record["val"]["metrics"]
        run("predict", run_dir, "--split", "test", "--example")
        assert (tmp_path / name / "r1" / "predictions_test.parquet").exists()


def test_tabpfn_predict_and_benchmark_plumbing(fake_features):
    """Without the gated weights: a stand-in regressor checks row routing, NaN for unknown
    stations and the benchmark record."""
    from sklearn.linear_model import LinearRegression

    from forecast_correction.models.tabpfn_station import TabPFNStation

    class Stub:
        def fit(self, X, y):
            self.m = LinearRegression().fit(np.nan_to_num(X), y)
            return self

        def predict(self, X):
            return self.m.predict(np.nan_to_num(X))

    f = fake_features(n_stations=3, days=4)
    train = subset(f, (f.table["station_id"] != 1002).to_numpy())  # station 1002 has no context
    model = TabPFNStation(max_context=50, device="cpu")
    model._regressor = Stub()
    model.fit(train)
    pred = model.predict(f)
    unknown = (f.table["station_id"] == 1002).to_numpy()
    assert np.isnan(pred[unknown]).all() and not np.isnan(pred[~unknown]).any()
    assert {t["context_rows"] for t in model.timings if "skipped" not in t} == {50}
    bench = model.benchmark(1000, "err_t2m_1h", f.table.filter(pl.col("station_id") == 1000))
    assert bench["context_rows"] == 50 and bench["query_rows"] == 96 and bench["estimate_full_run_h"] >= 0


def test_missing_predictions_do_not_poison_metrics():
    """TabPFN predicts NaN for a station without context: those rows are null and skipped."""
    f = Features.load(EXAMPLE_STEM)
    pred = np.zeros((f.table.height, 8), np.float32)
    pred[(f.table["station_id"] == 98230).to_numpy()] = np.nan
    rows = to_predictions(f, pred, "x")
    assert rows["pred_err"].is_nan().sum() == 0 and rows["pred_err"].null_count() == 8 * 24
    m = metrics(rows)
    assert m["mae"].is_finite().all() and m["rmse"].is_finite().all()
    raw = metrics(to_predictions(subset(f, (f.table["station_id"] != 98230).to_numpy()), np.zeros((24, 8)), "x"))
    np.testing.assert_allclose(m["mae"], raw["mae"])  # = scoring only the other station
    # NaN that reaches metrics another way is skipped too
    assert metrics(rows.with_columns(pl.col("pred_err").fill_null(float("nan"))))["mae"].is_finite().all()


def test_predict_run_gives_rolling_bias_the_days_before_the_split(fake_features, tmp_path):
    from forecast_correction.models.runner import fit_run, predict_run

    f = fake_features(n_stations=2, days=80)
    t0 = f.table["issue_time"].min()
    splits = Splits(train_end=t0 + 20 * D, val_end=t0 + 40 * D, cal_end=t0 + 60 * D, test_end=t0 + 80 * D)
    run_dir = fit_run("rolling_bias", f, splits, out_root=tmp_path, run_id="r")
    predict_run(run_dir, f, "test")
    rows = pl.read_parquet(run_dir / "predictions_test.parquet")
    # same as rolling over the whole series: the test year does not start from stale history
    full = to_predictions(f, RollingBias().predict(f), "rolling_bias")
    want = rows.select("station_id", "issue_time", "variable", "horizon_h").join(
        full, on=["station_id", "issue_time", "variable", "horizon_h"], how="left"
    )
    np.testing.assert_allclose(rows["pred_err"], want["pred_err"], atol=1e-5)
    first = rows.filter(pl.col("issue_time") == splits.cal_end)
    assert (first["pred_err"] != 0).all()
    record = __import__("json").loads((run_dir / "run.json").read_text())
    timing = record["evaluations"]["test"]["predict"]
    assert timing["ms_per_sample"] >= 0 and timing["live_hour_samples"] == 2
    assert record["fit"]["ms_per_train_sample"] >= 0


def test_predicting_an_empty_split_says_so(fake_features, tmp_path):
    from forecast_correction.models.runner import fit_run, predict_run

    f = fake_features(n_stations=1, days=20)
    t0 = f.table["issue_time"].min()
    run_dir = fit_run("raw", f, Splits(train_end=t0 + 10 * D, val_end=t0 + 20 * D), out_root=tmp_path, run_id="r")
    with pytest.raises(ValueError, match="no rows for split 'test'"):
        predict_run(run_dir, f, "test")
