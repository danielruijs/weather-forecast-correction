"""Monthly retraining (#15): retrain the published model on all data, calibrate on the following window, publish it for the
hourly predictor, one version per month, and a failed month leaves the previous model active."""

import json
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from forecast_correction import live
from forecast_correction.models.data import Splits, subset
from forecast_correction.models.runner import calibrate_run, fit_run, retrain_month

D = timedelta(days=1)
SMALL = {"max_epochs": 1, "d_model": 8, "heads": 2, "head_hidden": 16, "batch_size": 256, "device": "cpu"}


@pytest.mark.fit
def test_monthly_retrain_publishes_one_calibrated_version_per_month(fake_features, tmp_path):
    features_dir, models = tmp_path / "features", tmp_path / "models"
    f = fake_features(n_stations=2, days=92)  # 2025-03-01 … 2025-05-31
    for month in (3, 4, 5):
        subset(f, (f.table["issue_time"].dt.month() == month).to_numpy()).save(features_dir / f"2025-{month:02d}")

    # the published comparison model: trained to 2025-03-20, calibrated on the rest of March
    t0 = datetime(2025, 3, 1, tzinfo=UTC)
    splits = Splits(train_end=t0 + 20 * D, val_end=t0 + 20 * D, cal_end=t0 + 31 * D)
    base = fit_run("transformer", f, splits, SMALL, models, "base")
    calibrate_run(base, f, out=models / "comparison" / "20250401T000000Z" / "published_model.json")

    cal = timedelta(days=20)
    may = retrain_month(datetime(2025, 5, 1, tzinfo=UTC), features_dir, models, cal)
    assert may == models / "comparison" / "20250401T000000Z" / "monthly" / "2025-05" / "published_model.json"
    assert live.newest_published(models) == may and not may.with_name("candidate.json").exists()
    record = json.loads(may.read_text())
    assert record["retrain"]["train"] == ["2025-03-01T00:00:00+00:00", "2025-04-11T00:00:00+00:00"]
    assert record["retrain"]["calibration"] == ["2025-04-11T00:00:00+00:00", "2025-05-01T00:00:00+00:00"]
    assert record["training_cutoff"] == "2025-04-10T23:00:00+00:00" and len(record["intervals"]) == 8
    b = live.load_bundle(may, models)
    assert b.version == record["version"] and b.model.config.init_from is None  # from scratch, as the base
    assert b.model.config.d_model == SMALL["d_model"]

    # calibration only scores outcomes known at the cutoff
    run = models / "transformer" / record["version"]
    cal_rows = pl.read_parquet(run / "predictions_cal.parquet").filter(pl.col("err").is_not_null())
    assert cal_rows["target_time"].max() <= datetime(2025, 4, 30, 23, tzinfo=UTC)

    # a rerun of the month changes nothing
    runs = sorted((models / "transformer").iterdir())
    assert retrain_month(datetime(2025, 5, 1, tzinfo=UTC), features_dir, models, cal) == may
    assert sorted((models / "transformer").iterdir()) == runs

    # the next month retrains on all data again and becomes active
    june = retrain_month(datetime(2025, 6, 1, tzinfo=UTC), features_dir, models, cal)
    assert json.loads(june.read_text())["retrain"]["train"][0] == "2025-03-01T00:00:00+00:00"
    assert live.newest_published(models) == june

    # a failed month (its features are missing) publishes nothing: June stays active
    with pytest.raises(FileNotFoundError, match="feature months"):
        retrain_month(datetime(2025, 7, 1, tzinfo=UTC), features_dir, models, cal)
    assert live.newest_published(models) == june and not june.parents[1].joinpath("2025-07", "published_model.json").exists()

    # a month whose calibration window starts before the published model's cutoff adds nothing
    with pytest.raises(ValueError, match="nothing new"):
        retrain_month(datetime(2025, 4, 1, tzinfo=UTC), features_dir, models, cal)
    assert live.newest_published(models, monthly=False).parent.name == "20250401T000000Z"
