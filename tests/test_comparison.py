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
        for m, p in (("raw", {}), ("rolling_bias", {}), ("last_error", {}), ("xgboost", XGB))
    ]

    sel_path = compare_runs(runs, tmp_path / "comparison", "c")
    sel = json.loads(sel_path.read_text())
    assert sel["ranking"][0]["model"] == sel["winner"]
    assert set(sel["candidates"]) == {"raw", "rolling_bias", "last_error", "xgboost"}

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
    assert table["label"].n_unique() == 5 and table["training_cutoff"].is_not_null().all()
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


# --- review fixes (#29) -------------------------------------------------------------------------

from datetime import UTC, datetime  # noqa: E402

from forecast_correction.models.data import select, subset  # noqa: E402
from forecast_correction.models.predictions import PREDICTION_SCHEMA  # noqa: E402

SPLITS_DAYS = (20, 40, 50, 60)  # train_end, val_end, cal_end, test_end in days after the first hour


def _flow(fake_features, tmp_path, start_days=0, stations=None, models=("raw", "rolling_bias")):
    """Candidates fit on data from ``start_days`` on, compared; returns (features, splits, runs, selection)."""
    f = fake_features(n_stations=2, days=SPLITS_DAYS[-1])
    t0 = f.table["issue_time"].min()
    splits = Splits(*(t0 + d * D for d in SPLITS_DAYS))
    fit_on = subset(f, (f.table["issue_time"] >= t0 + start_days * D).to_numpy())
    runs = [fit_run(m, fit_on, splits, out_root=tmp_path, run_id="r", data_args={"stations": stations}) for m in models]
    return f, splits, runs, compare_runs(runs, tmp_path / "comparison", "c")


def test_refit_trains_from_the_winners_first_training_hour(fake_features, tmp_path):
    # the candidates started 5 days in; loading earlier months must not add them to the refit
    f, splits, _, sel_path = _flow(fake_features, tmp_path, start_days=5)
    t0 = f.table["issue_time"].min()
    record = json.loads((refit_winner(sel_path, f, tmp_path / "refit") / "run.json").read_text())
    assert datetime.fromisoformat(record["data"]["train"]["first_issue_time"]) == t0 + 5 * D
    refit_splits = Splits.from_json(record["splits"])
    assert refit_splits.start == t0 + 5 * D and refit_splits.train_end == splits.val_end


def test_station_order_does_not_matter_but_the_set_does(fake_features, tmp_path):
    f, _, runs, sel_path = _flow(fake_features, tmp_path, stations=[1001, 1000])
    # same stations in another order: accepted everywhere
    sel = compare_runs(runs[:1] + [runs[1]], tmp_path / "comparison", "c2")
    refit = refit_winner(sel, f, tmp_path / "refit", {"stations": [1000, 1001]})
    calibrate_run(refit, f, data_args={"stations": [1000, 1001]})
    predict_run(refit, f, "test", data_args={"stations": [1001, 1000]})
    # another set: refused by calibrate and predict (and refit), so intervals never cover other stations
    for call in (
        lambda: calibrate_run(refit, f, data_args={"stations": [1000]}),
        lambda: predict_run(refit, f, "test", data_args={"stations": None}),
        lambda: refit_winner(sel, f, tmp_path / "refit", {"stations": [1000]}),
    ):
        with pytest.raises(ValueError, match="stations"):
            call()
    published = json.loads((sel.parent / "published_model.json").read_text())
    assert sorted(published["stations"]) == [1000, 1001]


def test_compare_refuses_a_candidate_with_an_empty_predictions_file(fake_features, tmp_path):
    _, _, runs, _ = _flow(fake_features, tmp_path)
    pl.DataFrame(schema=PREDICTION_SCHEMA).write_parquet(runs[1] / "predictions_val.parquet")
    with pytest.raises(ValueError, match="no validation predictions for"):
        compare_runs(runs, tmp_path / "comparison", "empty")


def test_calibrate_replaces_old_intervals_everywhere(fake_features, tmp_path):
    f, splits, _, sel_path = _flow(fake_features, tmp_path)
    refit = refit_winner(sel_path, f, tmp_path / "refit")
    predict_run(refit, f, "test")  # before calibrate: no intervals yet
    assert "lower" not in pl.read_parquet(refit / "predictions_test.parquet").columns
    # a stale q from an earlier calibration must not reach the new calibration predictions
    from forecast_correction.models.predictions import OUTPUTS

    winner = json.loads(sel_path.read_text())["winner"]
    pl.DataFrame(
        [{"model": winner, "variable": v, "horizon_h": h, "n": 1, "q": 1e6} for v, h in OUTPUTS],
        schema_overrides={"horizon_h": pl.Int8},
    ).write_parquet(refit / "interval_widths.parquet")

    calibrate_run(refit, f)
    q1 = pl.read_parquet(refit / "interval_widths.parquet")
    record = json.loads((refit / "run.json").read_text())
    for split in ("cal", "test"):
        rows = pl.read_parquet(refit / f"predictions_{split}.parquet")
        known = rows.filter(pl.col("pred_err").is_not_null() & pl.col("forecast").is_not_null())
        assert known["lower"].is_not_null().all() and ((known["upper"] - known["lower"]) < 1e5).all(), split
        met = pl.read_parquet(refit / f"metrics_{split}.parquet")
        assert met["coverage"].is_not_null().all()
        # run.json says the same as the metrics file
        assert [m["coverage"] for m in record["evaluations"][split]["metrics"]] == met["coverage"].to_list()

    calibrate_run(refit, f)  # again: the same intervals, not built on the previous ones
    assert pl.read_parquet(refit / "interval_widths.parquet").equals(q1)

    # a calibration that fails (data without the calibration year) leaves the run as it was
    no_cal = subset(f, (f.table["issue_time"] < splits.val_end).to_numpy())
    with pytest.raises(ValueError, match="no rows for split 'cal'"):
        calibrate_run(refit, no_cal)
    assert pl.read_parquet(refit / "interval_widths.parquet").equals(q1)
    assert not (refit / "interval_widths.previous.parquet").exists()


def test_calibrate_updates_both_validation_records(fake_features, tmp_path):
    f, _, runs, _ = _flow(fake_features, tmp_path)
    run = runs[1]
    predict_run(run, f, "val")  # now in run.json twice: fit_run's "val" and evaluations["val"]
    calibrate_run(run, f)
    record = json.loads((run / "run.json").read_text())
    expected = pl.read_parquet(run / "metrics_val.parquet")["coverage"].to_list()
    assert [m["coverage"] for m in record["val"]["metrics"]] == expected
    assert [m["coverage"] for m in record["evaluations"]["val"]["metrics"]] == expected


def test_refit_of_raw_checks_the_comparisons_stations(fake_features, tmp_path):
    f, _, runs, sel_path = _flow(fake_features, tmp_path, stations=[1000, 1001], models=("rolling_bias",))
    sel = json.loads(sel_path.read_text())
    sel["winner"] = "raw"  # raw MEPS won without being a candidate run
    raw_sel = tmp_path / "raw_sel" / "model_selection.json"
    raw_sel.parent.mkdir()
    raw_sel.write_text(json.dumps(sel))
    with pytest.raises(ValueError, match="stations"):
        refit_winner(raw_sel, f, tmp_path / "refit", {"stations": [1000]})
    refit = refit_winner(raw_sel, f, tmp_path / "refit", {"stations": [1001, 1000]})
    assert json.loads((refit / "run.json").read_text())["model"] == "raw"


def test_report_survives_missing_values(fake_features, tmp_path):
    from forecast_correction.models.report import report

    f, _, runs, sel_path = _flow(fake_features, tmp_path)
    refit = refit_winner(sel_path, f, tmp_path / "refit")
    calibrate_run(refit, f)
    for r in (*runs, refit):
        predict_run(r, f, "test")
    stations = pl.DataFrame({"station_id": [1000, 1001], "lat": [60.0, 61.0], "lon": [15.0, 16.0]})
    stations.write_parquet(tmp_path / "stations.parquet")
    # station 1000 (the default): no temperature observation all test period, and no precipitation rows
    rows = pl.read_parquet(refit / "predictions_test.parquet")
    rows = rows.filter(~((pl.col("station_id") == 1000) & (pl.col("variable") == "precip"))).with_columns(
        observed=pl.when((pl.col("station_id") == 1000)).then(None).otherwise(pl.col("observed"))
    )
    rows.write_parquet(refit / "predictions_test.parquet")
    out = report(sel_path, refit, tmp_path, out=tmp_path / "rep", stations_path=tmp_path / "stations.parquet")
    assert (out / "station_week.png").stat().st_size > 0 and (out / "station_map.png").stat().st_size > 0
    assert not (out / "station_week_precip.png").exists()  # skipped with a warning, not a crash
    # no precipitation predictions at all: the map shows empty panels instead of failing
    rows.filter(pl.col("variable") == "t2m").write_parquet(refit / "predictions_test.parquet")
    report(sel_path, refit, tmp_path, out=tmp_path / "rep2", stations_path=tmp_path / "stations.parquet")


def test_report_table_shows_a_dash_for_undefined_values():
    from forecast_correction.features.builder import HORIZONS
    from forecast_correction.models.report import _markdown

    def model(label, change=None):
        change = change or {}
        return [
            {"label": label, "training_cutoff": "2024-11-30T23:00:00+00:00", "variable": v, "horizon_h": h,
             "mae": 1.0, "mae_wet": 0.5 if v == "precip" else None, "rmse": 1.0, "rmse_raw": 2.0} | change.get((v, h), {})
            for v in ("t2m", "precip") for h in HORIZONS
        ]

    t = pl.DataFrame([
        *model("ok"),
        *model("dry", {("precip", 6): {"mae_wet": None}}),      # no wet hours
        *model("perfect_raw", {("t2m", 1): {"rmse_raw": 0.0}}),  # raw RMSE 0: skill undefined
        *[r for r in model("partial") if not (r["variable"] == "precip" and r["horizon_h"] == 24)],  # an output missing
    ])
    lines = {line.split(" | ")[0].strip("| "): line for line in _markdown(t).splitlines() if line.startswith("| ")}
    assert lines["ok"].endswith("| 0.5000 |") and "–" not in lines["ok"]
    assert "–" in lines["dry"] and lines["dry"].endswith("| 0.5000 |")
    assert lines["perfect_raw"].endswith("| – |") and lines["partial"].endswith("| – |")


def test_station_week_without_any_observation(tmp_path):
    from forecast_correction.models.report import station_week

    week = datetime(2025, 1, 6, tzinfo=UTC)
    n = 7 * 24
    times = pl.datetime_range(week, week + timedelta(hours=n - 1), "1h", eager=True, time_zone="UTC")
    pred = pl.DataFrame({
        "model": "m", "station_id": 1, "issue_time": times - timedelta(hours=1), "variable": "t2m", "horizon_h": 1,
        "target_time": times, "forecast": 1.0, "pred_err": None, "corrected": None, "err": None, "observed": None,
    }).select(pl.col(c).cast(d) for c, d in PREDICTION_SCHEMA.items())  # an outage, and no prediction
    station_week(pred, tmp_path / "w.png", 1, week)
    assert (tmp_path / "w.png").stat().st_size > 0


def test_station_week_labels_a_line_where_it_ends(tmp_path, monkeypatch):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.axes import Axes

    from forecast_correction.models.report import station_week

    week = datetime(2025, 1, 6, tzinfo=UTC)
    times = pl.datetime_range(week, week + timedelta(hours=7 * 24 - 1), "1h", eager=True, time_zone="UTC")
    last_obs = week + timedelta(days=6) - timedelta(hours=1)  # the gauge stops a day early
    pred = pl.DataFrame({
        "model": "m", "station_id": 1, "issue_time": times - timedelta(hours=1), "variable": "t2m", "horizon_h": 1,
        "target_time": times, "forecast": 1.0, "pred_err": 0.5, "corrected": 1.5, "err": 0.2,
    }).with_columns(observed=pl.when(pl.col("target_time") <= last_obs).then(1.2)).select(
        pl.col(c).cast(d) for c, d in PREDICTION_SCHEMA.items()
    )
    placed = {}
    orig = Axes.annotate
    monkeypatch.setattr(Axes, "annotate", lambda self, text, xy, *a, **k: placed.setdefault(text, xy) and orig(self, text, xy, *a, **k))
    station_week(pred, tmp_path / "w.png", 1, week)
    assert placed["observed"][0] == last_obs and placed["raw MEPS"][0] == times[-1]


def test_xgboost_resolves_the_device_once_and_predicts_on_cpu(fake_features, monkeypatch):
    import torch

    from forecast_correction.models.xgb import XGBoostModel

    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: calls.append(1) or False)
    f = fake_features(n_stations=2, days=40)
    t0 = f.table["issue_time"].min()
    splits = Splits(train_end=t0 + 20 * D, val_end=t0 + 40 * D)
    model = XGBoostModel(**{**XGB, "grid": [{"max_depth": 2, "learning_rate": 0.3}, {"max_depth": 3, "learning_rate": 0.3}]})
    info = model.fit(select(f, splits, "train"), select(f, splits, "val"))
    assert len(calls) == 1 and info["device"] == "cpu"
    assert all(r.get_params()["device"] == "cpu" for r in model.boosters.values() if r is not None)


def test_sequence_refit_replays_the_learning_rates(fake_features, tmp_path, caplog):
    from forecast_correction.models.sequence import LSTMModel

    small = {"max_epochs": 3, "d_model": 8, "layers": 1, "head_hidden": 8, "batch_size": 64, "device": "cpu"}
    f = fake_features(n_stations=2, days=12)
    t0 = f.table["issue_time"].min()
    splits = Splits(train_end=t0 + 8 * D, val_end=t0 + 12 * D)
    info = LSTMModel(**small).fit(select(f, splits, "train"), select(f, splits, "val"))
    assert all(row["lr"] == 1e-3 for row in info["history"][:2])  # recorded every epoch

    history = [{"epoch": i, "lr": lr} for i, lr in enumerate((1e-3, 5e-4, 5e-4, 2.5e-4))]
    assert LSTMModel.refit_config({"best_epoch": 2, "history": history}) == {"max_epochs": 3, "lr_schedule": [1e-3, 5e-4, 5e-4]}
    old = [{"epoch": i} for i in range(4)]  # recorded before lr was: refit at the constant rate
    assert LSTMModel.refit_config({"best_epoch": 2, "history": old}) == {"max_epochs": 3, "lr_schedule": None}

    refit = LSTMModel(**small | {"lr_schedule": [1e-3, 1e-4]})
    info = refit.fit(select(f, Splits(train_end=t0 + 12 * D, val_end=t0 + 12 * D), "train"), None)
    assert [row["lr"] for row in info["history"]] == [1e-3, 1e-4, 1e-4]  # the last rate is kept
    refit.save(tmp_path / "m")
    assert load_model(tmp_path / "m").config.lr_schedule == [1e-3, 1e-4]
    # with validation, the schedule is the plateau scheduler's again (and the log says so)
    info = LSTMModel(**small | {"lr_schedule": [1e-4]}).fit(select(f, splits, "train"), select(f, splits, "val"))
    assert info["history"][0]["lr"] == 1e-3 and "lr_schedule is ignored" in caplog.text


# --- yearly updates (#16) ----------------------------------------------------------------------


def test_yearly_cutoffs_are_anniversaries_of_the_final_cutoff():
    from forecast_correction.models.runner import yearly_cutoffs

    final = datetime(2024, 11, 23, tzinfo=UTC)
    cutoffs = yearly_cutoffs(datetime(2016, 11, 8, 3, tzinfo=UTC), final)
    assert cutoffs[0] == datetime(2017, 11, 23, tzinfo=UTC) and cutoffs[-1] == final and len(cutoffs) == 8
    # start and final in the same year (pilot data): one checkpoint, not none
    assert yearly_cutoffs(datetime(2024, 3, 1, tzinfo=UTC), final) == [final]
    # 29 February falls on 28 February in the other years
    leap_day = datetime(2024, 2, 29, tzinfo=UTC)
    assert yearly_cutoffs(datetime(2022, 6, 1, tzinfo=UTC), leap_day) == [datetime(2023, 2, 28, tzinfo=UTC), leap_day]


def test_yearly_updates_say_to_run_on_modal_when_the_winners_run_is_not_here(fake_features, tmp_path):
    from forecast_correction.models.runner import yearly_updates

    features, _, _, selection_path = _flow(fake_features, tmp_path)
    selection_record = json.loads(selection_path.read_text())
    selection_record["candidates"]["transformer"] = "/data/models/transformer/not-here"
    selection_record["winner"] = "transformer"
    selection_path.write_text(json.dumps(selection_record))
    with pytest.raises(FileNotFoundError, match="on Modal"):
        yearly_updates(selection_path, features, tmp_path / "yearly")


@pytest.mark.fit
def test_yearly_updates_warm_start_each_year_and_score_the_test_year(fake_features, tmp_path):
    import torch

    from forecast_correction.models.report import yearly_updates_figure
    from forecast_correction.models.runner import yearly_updates
    from forecast_correction.models.sequence import TransformerModel

    small = {"max_epochs": 2, "d_model": 8, "heads": 2, "head_hidden": 16, "batch_size": 128, "device": "cpu"}
    features, splits, _, selection_path = _flow(fake_features, tmp_path)
    first_hour = features.table["issue_time"].min()
    transformer_run = fit_run("transformer", features, splits, small, out_root=tmp_path, run_id="r")
    selection_record = json.loads(selection_path.read_text())
    # transformer wins, whatever ranks first on fake data
    selection_record["candidates"]["transformer"] = str(transformer_run)
    selection_record["winner"] = "transformer"
    selection_path.write_text(json.dumps(selection_record))

    cutoffs = [first_hour + days * D for days in (20, 30, 40)]
    checkpoints_path = yearly_updates(selection_path, features, tmp_path / "yearly", cutoffs=cutoffs)
    checkpoints = json.loads(checkpoints_path.read_text())["checkpoints"]

    assert [checkpoint["cutoff"] for checkpoint in checkpoints] == [cutoff.isoformat() for cutoff in cutoffs]
    assert checkpoints[0]["warm_start_from"] is None and checkpoints[1]["warm_start_from"] == checkpoints[0]["run"]
    # each update trains on its new year only, and keeps the first checkpoint's normalisation
    assert datetime.fromisoformat(checkpoints[1]["first_issue_time"]) == cutoffs[0]
    assert all(checkpoint["samples"] > 0 for checkpoint in checkpoints)

    first, second = (load_model(Path(checkpoint["run"]) / "model") for checkpoint in checkpoints[:2])
    assert first.norm == second.norm

    # init_from starts from the previous weights: with lr 0 (so no weight decay either) they stay exactly as loaded
    first_weights = str(Path(checkpoints[0]["run"]) / "model")
    unchanged = TransformerModel(**small | {"init_from": first_weights, "lr": 0.0, "max_epochs": 1})
    unchanged.fit(select(features, splits, "train"))
    pairs = zip(first.net.state_dict().values(), unchanged.net.state_dict().values(), strict=True)
    assert all(torch.equal(before, after) for before, after in pairs)

    curve = pl.read_parquet(checkpoints_path.parent / "yearly_mae.parquet")
    assert curve["cutoff"].n_unique() == 3 and curve.height == 3 * 8
    # same test hours for every checkpoint
    assert curve.group_by("variable", "horizon_h").agg(pl.col("n").n_unique())["n"].max() == 1
    assert curve["mae"].is_finite().all()

    last_checkpoint = curve.filter(pl.col("cutoff") == pl.col("cutoff").max())  # stands in for the published model
    yearly_updates_figure(curve, checkpoints_path.parent / "yearly_updates.png", published=last_checkpoint)
    assert (checkpoints_path.parent / "yearly_updates.png").exists()
    # no published rows: the figure is drawn without the stars
    yearly_updates_figure(curve, checkpoints_path.parent / "no_published.png", published=last_checkpoint.clear())
    assert (checkpoints_path.parent / "no_published.png").exists()

    # a warm start from a checkpoint with another network size fails before training
    with pytest.raises(ValueError, match="d_model"):
        TransformerModel(**small | {"init_from": first_weights, "d_model": 16}).fit(select(features, splits, "train"))

    # a rerun trains nothing and only scores the frozen checkpoints again (resumes a failed scoring)
    frozen_before = checkpoints_path.read_text()
    runs_before = sorted((tmp_path / "yearly" / "transformer").iterdir())
    (checkpoints_path.parent / "yearly_mae.parquet").unlink()
    yearly_updates(selection_path, features, tmp_path / "yearly", cutoffs=cutoffs)
    assert checkpoints_path.read_text() == frozen_before
    assert sorted((tmp_path / "yearly" / "transformer").iterdir()) == runs_before
    assert pl.read_parquet(checkpoints_path.parent / "yearly_mae.parquet").equals(curve)

    checkpoints_path.unlink()
    selection_record["winner"] = "rolling_bias"
    selection_path.write_text(json.dumps(selection_record))
    with pytest.raises(NotImplementedError):
        yearly_updates(selection_path, features, tmp_path / "yearly")
