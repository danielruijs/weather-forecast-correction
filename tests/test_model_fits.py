"""Small fits on synthetic data: every model trains, saves, reloads to identical predictions, emits
the common format and beats raw MEPS on an easy signal. Marked ``fit``; run with ``pytest -m fit``."""

import json

import numpy as np
import polars as pl
import pytest

from forecast_correction.features.builder import Features
from forecast_correction.models.base import load_model
from forecast_correction.models.data import Splits, select
from forecast_correction.models.runner import fit_run, predict_run

pytestmark = pytest.mark.fit

SMALL = {
    "xgboost": {"n_estimators": 200, "grid": [{"max_depth": 3, "learning_rate": 0.1}], "n_jobs": 2},
    "lstm": {"max_epochs": 4, "d_model": 16, "head_hidden": 32, "batch_size": 128, "device": "cpu"},
    "transformer": {"max_epochs": 4, "d_model": 16, "heads": 2, "head_hidden": 32, "batch_size": 128, "device": "cpu"},
}


@pytest.fixture(scope="module")
def data():
    from conftest import make_fake_features

    f = make_fake_features(n_stations=3, days=30)
    t0 = f.table["issue_time"].min()
    return f, Splits.chronological(t0, f.table["issue_time"].max())


@pytest.mark.parametrize("name", sorted(SMALL))
def test_fit_save_reload_predict(name, data, tmp_path):
    f, splits = data
    run_dir = fit_run(name, f, splits, SMALL[name], tmp_path, "r")
    record = json.loads((run_dir / "run.json").read_text())
    assert record["fit"]["seconds"] > 0 and record["fit"]["peak_rss_mb"] > 0
    val = select(f, splits, "val")
    rows = pl.read_parquet(run_dir / "predictions_val.parquet")
    assert rows.height == 8 * val.table.height and rows["pred_err"].is_not_null().all()

    model = load_model(run_dir / "model")
    np.testing.assert_allclose(model.predict(val), load_model(run_dir / "model").predict(val), rtol=1e-6)
    # works without labels (live mode)
    assert model.predict(Features(val.table.drop([c for c in val.table.columns if c.startswith("err_")]), val.seq)).shape == (val.table.height, 8)

    t2m = pl.DataFrame(record["val"]["metrics"]).filter(pl.col("variable") == "t2m")
    assert (t2m["mae"] < t2m["mae_raw"]).all(), t2m

    m = predict_run(run_dir, f, "test")
    assert m.height == 8
