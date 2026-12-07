"""Model comparison flow (#12): compare → refit → calibrate → predict test, on small fake data."""

import json
from datetime import timedelta
from pathlib import Path

import polars as pl
import pytest

from forecast_correction.models.base import load_model
from forecast_correction.models.data import Splits
from forecast_correction.models.runner import (
    calibrate_run,
    compare_runs,
    fit_run,
    predict_run,
    refit_winner,
)

D = timedelta(days=1)
XGB = {"n_estimators": 50, "grid": [{"max_depth": 2, "learning_rate": 0.3}], "n_jobs": 2}


def test_compare_refit_calibrate_and_test(fake_features, tmp_path):
    f = fake_features(n_stations=2, days=80)
    t0 = f.table["issue_time"].min()
    splits = Splits(train_end=t0 + 20 * D, val_end=t0 + 40 * D, cal_end=t0 + 60 * D, test_end=t0 + 80 * D)
    runs = [
        fit_run(m, f, splits, p, out_root=tmp_path, run_id="r")
        for m, p in (("raw", {}), ("rolling_bias", {}), ("xgboost", XGB))
    ]

    sel_path = compare_runs(runs, tmp_path / "comparison", "c")
    sel = json.loads(sel_path.read_text())
    assert sel["ranking"][0]["model"] == sel["winner"]
    assert set(sel["candidates"]) == {"raw", "rolling_bias", "xgboost"}

    # paths stay as given (made absolute), not resolved through symlinks such as a volume mount
    link = tmp_path / "link"
    link.symlink_to(tmp_path)
    sel2 = json.loads(compare_runs([link / r.relative_to(tmp_path) for r in runs], tmp_path / "comparison", "c2").read_text())
    assert all(p.startswith(str(link)) for p in sel2["candidates"].values())

    # refit whatever won on train + validation, then calibrate and score the test split
    refit = refit_winner(sel_path, f, tmp_path / "refit")
    record = json.loads((refit / "run.json").read_text())
    assert Splits.from_json(record["splits"]).train_end == splits.val_end and "val" not in record

    published_path = calibrate_run(refit, f)
    assert published_path.parent == sel_path.parent and not (refit / "published_model.json").exists()
    published = json.loads(published_path.read_text())
    assert published["model"] == sel["winner"] and len(published["intervals"]) == 8
    assert load_model(Path(published["weights"])).name == sel["winner"]
    assert published["training_cutoff"] == (splits.val_end - timedelta(hours=1)).isoformat()

    # refusing data that stop before the end of validation
    from forecast_correction.models.data import subset

    short = subset(f, (f.table["issue_time"] < splits.val_end - 2 * D).to_numpy())
    with pytest.raises(ValueError, match="do not cover"):
        refit_winner(sel_path, short, tmp_path / "refit")
    # ... that start after the winner's first training hour (these splits have no start)
    late = subset(f, (f.table["issue_time"] >= t0 + 5 * D).to_numpy())
    with pytest.raises(ValueError, match="do not cover"):
        refit_winner(sel_path, late, tmp_path / "refit")
    # ... or other stations than the winner was fit on (every winner here is a candidate run)
    with pytest.raises(ValueError, match="stations"):
        refit_winner(sel_path, f, tmp_path / "refit", {"stations": [1000]})

    predict_run(refit, f, "test")
    rows = pl.read_parquet(refit / "predictions_test.parquet")
    known = rows.filter(pl.col("forecast").is_not_null() & pl.col("pred_err").is_not_null())
    assert known["lower"].is_not_null().all() and (known["lower"] <= known["upper"]).all()
    assert pl.read_parquet(refit / "metrics_test.parquet")["coverage"].is_not_null().all()

    # report: test table with cutoffs and the three figures
    from forecast_correction.models.report import report

    for r in runs:
        predict_run(r, f, "test")
    stations = pl.DataFrame({"station_id": f.table["station_id"].unique().sort()}).with_columns(
        lat=60.0 + pl.int_range(pl.len()), lon=15.0 + pl.int_range(pl.len())
    )
    stations.write_parquet(tmp_path / "stations.parquet")
    out = report(sel_path, refit, tmp_path, stations_path=tmp_path / "stations.parquet")
    for name in ("test_metrics.md", "mae_by_horizon.png", "station_week.png", "station_week_precip.png", "station_map.png"):
        assert (out / name).stat().st_size > 0
    table = pl.read_parquet(out / "test_metrics.parquet")
    assert table["label"].n_unique() == 4 and table["training_cutoff"].is_not_null().all()
    assert f"{sel['winner']} (refit, published)" in (out / "test_metrics.md").read_text()


def test_compare_refuses_runs_on_different_splits(fake_features, tmp_path):
    f = fake_features(n_stations=2, days=40)
    t0 = f.table["issue_time"].min()
    a = fit_run("raw", f, Splits(train_end=t0 + 20 * D, val_end=t0 + 40 * D), out_root=tmp_path, run_id="a")
    b = fit_run("rolling_bias", f, Splits(train_end=t0 + 25 * D, val_end=t0 + 40 * D), out_root=tmp_path, run_id="b")
    with pytest.raises(ValueError, match="different splits"):
        compare_runs([a, b], tmp_path / "comparison")
    c = fit_run("rolling_bias", f, Splits(train_end=t0 + 20 * D, val_end=t0 + 40 * D), out_root=tmp_path, run_id="c",
                data_args={"stations": [1000]})
    with pytest.raises(ValueError, match="different stations"):
        compare_runs([a, c], tmp_path / "comparison")


def test_xgboost_refit_keeps_the_trees_chosen_on_validation(fake_features):
    from forecast_correction.models.data import select
    from forecast_correction.models.xgb import XGBoostModel

    f = fake_features(n_stations=2, days=40)
    t0 = f.table["issue_time"].min()
    splits = Splits(train_end=t0 + 20 * D, val_end=t0 + 40 * D)
    info = XGBoostModel(**XGB).fit(select(f, splits, "train"), select(f, splits, "val"))
    refit = XGBoostModel(**XGB, **XGBoostModel.refit_config(info))
    refit.fit(select(f, Splits(train_end=t0 + 40 * D, val_end=t0 + 40 * D), "train"), None)
    for label, chosen in info["chosen"].items():
        if chosen["best_iteration"] is not None:
            assert refit.boosters[label].get_booster().num_boosted_rounds() == chosen["best_iteration"] + 1
