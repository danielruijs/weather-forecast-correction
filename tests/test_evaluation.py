"""Metrics, conformal intervals and model selection on small hand-calculated examples (plan §8, #11)."""

import math
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from forecast_correction.models.predictions import (
    PREDICTION_SCHEMA,
    add_intervals,
    fit_intervals,
    metrics,
    rank_models,
)

T0 = datetime(2025, 1, 1, tzinfo=UTC)


def rows(model, variable, horizon, cases, station=1):
    """Prediction rows from (forecast, pred_err, err) triples, one issue hour apart."""
    out = []
    for i, (fc, pe, err) in enumerate(cases):
        corrected = None if pe is None else fc + pe
        if variable == "precip" and corrected is not None:
            corrected = max(corrected, 0.0)
        out.append({
            "model": model, "station_id": station, "issue_time": T0 + timedelta(hours=i),
            "variable": variable, "horizon_h": horizon, "target_time": T0 + timedelta(hours=i + horizon),
            "forecast": fc, "pred_err": pe, "corrected": corrected, "err": err, "observed": fc + err,
        })
    return pl.DataFrame(out, schema=PREDICTION_SCHEMA)


def test_precipitation_metrics_on_dry_hours_a_hit_a_miss_and_a_false_alarm():
    # (forecast, pred_err, err) → observed = forecast + err, corrected = max(0, forecast + pred_err)
    p = rows("m", "precip", 1, [
        (0.0, 0.0, 0.0),      # dry, correct no-rain, not wet
        (0.05, -0.05, -0.05), # dry, MEPS 0.05 mm is under the threshold: not wet
        (1.0, 0.5, 1.0),      # hit: corrected 1.5, observed 2.0, residual 0.5
        (0.0, 0.0, 0.6),      # miss: corrected 0, observed 0.6 (wet because observed), residual 0.6
        (0.4, 0.0, -0.4),     # false alarm: corrected 0.4, observed 0 (wet because MEPS), residual 0.4
    ])
    m = metrics(p).row(0, named=True)
    assert m["n"] == 5 and m["n_wet"] == 3
    assert m["mae"] == pytest.approx(1.5 / 5)
    assert m["rmse"] == pytest.approx(math.sqrt((0.25 + 0.36 + 0.16) / 5))
    assert m["mae_raw"] == pytest.approx(2.05 / 5)
    assert m["skill"] == pytest.approx(1 - 0.30 / 0.41)
    assert m["mae_wet"] == pytest.approx(1.5 / 3)
    assert m["rmse_wet"] == pytest.approx(math.sqrt(0.77 / 3))
    assert m["mae_wet_raw"] == pytest.approx(2.0 / 3)
    assert m["rmse_wet_raw"] == pytest.approx(math.sqrt((1.0 + 0.36 + 0.16) / 3))
    assert m["hit_rate"] == pytest.approx(3 / 5)  # 2 dry + 1 hit agree; the miss and the false alarm do not
    assert m["hit_rate_raw"] == pytest.approx(3 / 5)


def test_a_group_without_wet_hours_has_null_wet_metrics():
    m = metrics(rows("m", "precip", 6, [(0.0, 0.0, 0.0), (0.05, 0.0, 0.0)])).row(0, named=True)
    assert m["n_wet"] == 0 and m["mae_wet"] is None and m["rmse_wet"] is None
    assert m["hit_rate"] == 1.0


def test_conformal_quantile_is_the_finite_sample_rank():
    cal = pl.concat([
        rows("m", "t2m", 1, [(0.0, 0.0, float(i)) for i in range(1, 20)]),      # scores 1..19, n = 19
        rows("m", "precip", 1, [(1.0, 0.0, i / 10) for i in range(1, 10)]),     # scores 0.1..0.9, n = 9
        rows("m", "t2m", 6, [(0.0, 0.0, float(i)) for i in range(1, 9)]),       # n = 8: too few for 90 %
    ])
    q = {(r["variable"], r["horizon_h"]): r for r in fit_intervals(cal).iter_rows(named=True)}
    assert len(q) == 8  # every output, even without calibration rows
    assert q["t2m", 1]["q"] == 18.0  # ceil(20 * 0.9) = 18th smallest
    assert q["precip", 1]["q"] == pytest.approx(0.9)  # ceil(10 * 0.9) = 9th of 9
    assert q["t2m", 6]["q"] == math.inf and q["t2m", 12]["n"] == 0 and q["t2m", 12]["q"] == math.inf


def test_interval_bounds_coverage_and_width():
    q = pl.DataFrame(
        {"model": ["m", "m"], "variable": ["t2m", "precip"], "horizon_h": [1, 1], "n": [1, 1], "q": [2.0, 0.9]},
        schema_overrides={"horizon_h": pl.Int8},
    )
    t = add_intervals(pl.concat([
        rows("m", "t2m", 1, [(10.0, 1.0, 2.5), (10.0, 1.0, 3.5)]),  # interval 9..13: obs 12.5 in, 13.5 out
        rows("m", "precip", 1, [(0.2, -0.1, 0.3)]),                  # centre 0.1: lower −0.8 → 0, upper 1.0; obs 0.5 in
        rows("m", "precip", 1, [(0.0, -1.5, 0.0)], station=2),       # centre −1.5: both bounds → 0; obs 0 in
    ]), q)
    tt = t.filter(pl.col("variable") == "t2m")
    assert tt["lower"].to_list() == [9.0, 9.0] and tt["upper"].to_list() == [13.0, 13.0]
    pr = t.filter(pl.col("variable") == "precip").sort("station_id")
    assert pr["lower"].to_list() == [0.0, 0.0] and pr["upper"].to_list() == pytest.approx([1.0, 0.0])
    m = {r["variable"]: r for r in metrics(t).iter_rows(named=True)}
    assert m["t2m"]["coverage"] == 0.5 and m["t2m"]["width"] == 4.0
    assert m["precip"]["coverage"] == 1.0 and m["precip"]["width"] == pytest.approx(0.5)


def test_models_are_ranked_on_the_hours_every_model_predicts():
    # on its own rows b looks better (MAE 0.5 vs 0.55), but b has no prediction for hour 2;
    # on the common hour 1, a's residual is 0.1 and b's 0.5, so a wins
    val = pl.concat([
        rows("a", "t2m", 1, [(0.0, 0.9, 1.0), (0.0, 0.0, 1.0)]),
        rows("b", "t2m", 1, [(0.0, 0.5, 1.0), (0.0, None, 1.0)]),
    ])
    r = rank_models(val)
    assert r["model"].to_list() == ["a", "b", "raw"]  # raw MEPS added as the reference
    assert r["n"].to_list() == [1, 1, 1]
    assert r["score"].to_list() == pytest.approx([0.9, 0.5, 0.0])


def test_raw_meps_wins_when_no_model_beats_it():
    r = rank_models(rows("worse", "t2m", 1, [(0.0, -1.0, 1.0)]))  # residual 2 vs MEPS error 1
    assert r["model"].to_list() == ["raw", "worse"]


def test_cancelling_rain_does_not_win_on_precipitation():
    # MEPS: four drizzle false alarms (0.4 mm, observed 0) and one correct 1 mm hour.
    # "dry" predicts no rain anywhere: better MAE (1.0 / 5 vs 1.6 / 5) but worse RMSE (√(1/5) vs √(0.64/5))
    hours = [(0.4, -0.4)] * 4 + [(1.0, 0.0)]  # (forecast, err)
    val = pl.concat([
        rows("raw", "precip", 1, [(fc, 0.0, err) for fc, err in hours]),
        rows("dry", "precip", 1, [(fc, -fc, err) for fc, err in hours]),
    ])
    r = rank_models(val)
    assert r["model"].to_list() == ["raw", "dry"]
    assert r["score"].to_list() == pytest.approx([0.0, 1 - 1 / 0.8])


def test_ranking_refuses_duplicate_rows_and_no_common_hours():
    a = rows("a", "t2m", 1, [(0.0, 0.5, 1.0), (0.0, 0.5, 1.0)])
    with pytest.raises(ValueError, match="duplicate"):
        rank_models(pl.concat([a, a, rows("b", "t2m", 1, [(0.0, 0.5, 1.0)])]))
    with pytest.raises(ValueError, match="no hour"):
        rank_models(pl.concat([a, rows("b", "t2m", 1, [(0.0, None, 1.0), (0.0, None, 1.0)])]))
    for pe in (0.0, 0.5):  # raw MEPS error 0: skill is NaN (0 / 0) or −inf
        with pytest.raises(ValueError, match="not finite"):
            rank_models(pl.concat([rows(m, "t2m", 1, [(0.0, pe, 0.0)]) for m in ("a", "b")]))


def test_a_tie_with_raw_meps_goes_to_raw():
    # "zero" predicts no error everywhere, so its RMSE equals raw MEPS's: score 0, and "a" < "raw"
    r = rank_models(rows("a_zero", "t2m", 1, [(0.0, 0.0, 1.0), (0.0, 0.0, -1.0)]))
    assert r["model"].to_list() == ["raw", "a_zero"]
    assert r["score"].to_list() == pytest.approx([0.0, 0.0])


def test_ranking_refuses_a_missing_candidate_or_a_lost_output():
    a = pl.concat([rows("a", "t2m", 1, [(0.0, 0.5, 1.0)]), rows("a", "precip", 1, [(1.0, 0.5, 1.0)])])
    b_t2m = rows("b", "t2m", 1, [(0.0, 0.2, 1.0)])
    with pytest.raises(ValueError, match=r"no validation predictions for \['tabpfn'\]"):
        rank_models(pl.concat([a, b_t2m]).filter(pl.col("variable") == "t2m"), models=["a", "b", "tabpfn"])
    # b has no precip at all: precip would otherwise silently drop out of both scores
    with pytest.raises(ValueError, match="precip"):
        rank_models(pl.concat([a, b_t2m]))
    b_null = rows("b", "precip", 1, [(1.0, None, 1.0)])  # present but no prediction: same failure
    with pytest.raises(ValueError, match="precip"):
        rank_models(pl.concat([a, b_t2m, b_null]))
    assert rank_models(pl.concat([a, b_t2m, rows("b", "precip", 1, [(1.0, 0.9, 1.0)])]), models=["a", "b"])["outputs"].to_list() == [2, 2, 2]


def test_intervals_without_calibration_are_infinite_and_missing_bounds_are_not_covered():
    q = fit_intervals(rows("m", "t2m", 1, [(0.0, 0.0, float(i)) for i in range(1, 20)]))
    t = add_intervals(pl.concat([rows("m", "t2m", 1, [(10.0, 1.0, 2.5)]), rows("other", "t2m", 1, [(10.0, 1.0, 2.5)])]), q)
    other = t.filter(pl.col("model") == "other").row(0, named=True)
    assert other["lower"] == -math.inf and other["upper"] == math.inf  # no calibration: same as too few rows
    m = metrics(t.with_columns(pl.when(pl.col("model") == "m").then(None).otherwise(pl.col("upper")).alias("upper")))
    mm = m.filter(pl.col("model") == "m").row(0, named=True)
    assert mm["n"] == 1 and mm["n_interval"] == 0 and mm["coverage"] == 0.0


def test_conformal_rank_is_exact_for_other_coverages():
    cal = rows("m", "t2m", 1, [(0.0, 0.0, float(i)) for i in range(1, 20)])  # n = 19
    q = lambda c: fit_intervals(cal, coverage=c).filter(pl.col("horizon_h") == 1, pl.col("variable") == "t2m")["q"][0]  # noqa: E731
    assert q(0.95) == 19.0  # ceil(20 * 0.95) = 19
    assert q(0.8) == 16.0   # ceil(20 * 0.8) = 16, though 20 * 0.8 = 16.000000000000004 in floats
    assert q(0.5) == 10.0


def test_metrics_report_rmse_skill():
    m = metrics(rows("m", "t2m", 1, [(0.0, 0.5, 1.0), (0.0, 0.0, -1.0)])).row(0, named=True)
    assert m["skill_rmse"] == pytest.approx(1 - math.sqrt((0.25 + 1.0) / 2) / 1.0)


def test_a_tie_with_explicit_raw_rows_also_goes_to_raw():
    hours = [(0.0, 0.0, 1.0), (0.0, 0.0, -1.0)]
    r = rank_models(pl.concat([rows("raw", "t2m", 1, hours), rows("a", "t2m", 1, hours)]))
    assert r["model"].to_list() == ["raw", "a"]


def test_raw_need_not_have_rows_when_listed_as_a_candidate():
    r = rank_models(rows("a", "t2m", 1, [(0.0, 0.9, 1.0)]), models=["a", "raw"])
    assert r["model"].to_list() == ["a", "raw"]


def test_ranking_refuses_empty_validation_rows():
    with pytest.raises(ValueError, match="no hour"):
        rank_models(rows("a", "t2m", 1, []))


def test_precipitation_without_calibration_is_zero_to_infinity():
    t = add_intervals(rows("m", "precip", 1, [(0.2, -0.1, 0.3)]), fit_intervals(rows("x", "t2m", 1, [])))
    r = t.row(0, named=True)
    assert r["lower"] == 0.0 and r["upper"] == math.inf
    m = metrics(t).row(0, named=True)
    assert m["coverage"] == 1.0 and m["n_interval"] == 1 and m["width"] == math.inf


def test_calibration_skips_unscored_rows_and_rejects_bad_coverage():
    cal = pl.concat([
        rows("m", "t2m", 1, [(0.0, 0.0, 1.0)] * 3),
        rows("m", "t2m", 1, [(0.0, None, 1.0), (0.0, float("nan"), 1.0), (float("nan"), 0.0, 1.0)]),
    ])
    q = fit_intervals(cal).filter(pl.col("variable") == "t2m", pl.col("horizon_h") == 1).row(0, named=True)
    assert q["n"] == 3  # the same rows metrics scores
    assert fit_intervals(rows("m", "t2m", 1, [])).is_empty()
    for c in (0.0, 1.0, 1.5):
        with pytest.raises(ValueError, match="coverage"):
            fit_intervals(cal, coverage=c)


def test_missing_prediction_rows_get_null_bounds_and_are_not_scored():
    q = fit_intervals(rows("m", "t2m", 1, [(0.0, 0.0, float(i)) for i in range(1, 20)]))
    t = add_intervals(rows("m", "t2m", 1, [(10.0, 1.0, 2.5), (10.0, None, 2.5)]), q)
    assert t["lower"].null_count() == 1
    m = metrics(t).row(0, named=True)
    assert m["n"] == 1 and m["n_interval"] == 1 and m["coverage"] == 1.0
