"""Dashboard entries for the WN2 extension (#17): test-year MAE on common hours, scores, per station."""

import json
import math

import numpy as np
import polars as pl
import pytest

from forecast_correction.features.builder import LABELS
from forecast_correction.models.predictions import to_predictions
from forecast_correction.wn2 import dashboard_entries as de
from forecast_correction.wn2 import dashboard_refresh


@pytest.fixture
def setup(tmp_path):
    from conftest import make_fake_features

    f = make_fake_features(n_stations=3, days=6)
    y = f.table.select(pl.col(LABELS).cast(pl.Float32)).to_numpy()
    rng = np.random.default_rng(1)
    spread = np.nanstd(y, axis=0)
    preds = {}
    for (label, rel), noise in ((de.BASE, 0.6), (de.HEAD, 0.5)):
        pred = np.nan_to_num(y) + noise * spread * rng.normal(size=y.shape).astype(np.float32)
        if label == de.HEAD[0]:
            pred[:5] = np.nan  # the head lacks a few hours: both models must be scored without them
        rows = to_predictions(f, pred, label)
        (tmp_path / rel).mkdir(parents=True)
        rows.write_parquet(tmp_path / rel / "predictions_test.parquet")
        preds[label] = rows
    report = {split: {"ranking": [{"model": "wn2_pca16_s0", "score": 0.2485}, {"model": "transformer", "score": 0.2468},
                                  {"model": "raw", "score": 0.0}],
                      "effect_of_latents": {"head_minus_control": [-0.0058, -0.005], "mean": -0.0054, "seed_spread_head": 0.0006, "seed_spread_control": 0.0003},
                      "effect_of_pca16_latents": {"head_minus_control": [0.0017, 0.0005], "mean": 0.0011, "seed_spread_head": 0.0015, "seed_spread_control": 0.0003}}
              for split in ("val", "test")}
    return tmp_path, report, preds, f


def test_entries(setup):
    models_dir, report, preds, f = setup
    e = de.build_entries(models_dir, report)
    w = e["wn2"]
    assert [m["key"] for m in w["models"]] == ["transformer", "wn2_pca16_s0"]  # in LABELS order, only ranked ones
    assert [m["shown"] for m in w["models"]] == [True, True] and w["models"][1]["val_score"] == 0.2485
    assert w["effect"]["pca16"]["val"] == {"per_seed": [0.0017, 0.0005], "mean": 0.0011, "seed_spread": 0.0015}
    assert w["stations"] == 3 and {k for k in e if k.startswith("wn2:station:")} == {f"wn2:station:{s}" for s in (1000, 1001, 1002)}
    # MAE of +1 h temperature over all stations, on the hours both models predict, recomputed by hand
    key = ["station_id", "issue_time", "variable", "horizon_h"]
    b, h = (preds[k].filter((pl.col("variable") == "t2m") & (pl.col("horizon_h") == 1)) for k in (de.BASE[0], de.HEAD[0]))
    # scored as metrics() scores (SCORED: err, pred_err and the raw forecast known), for both models
    ok = b.join(h.select(*key, pl.col("pred_err").alias("h")), on=key).filter(
        pl.col("h").is_not_nan() & pl.col("err").is_not_null() & pl.col("err").is_not_nan() & pl.col("pred_err").is_not_nan()
        & pl.col("forecast").is_not_null() & pl.col("forecast").is_not_nan())
    row = next(r for r in w["test_by_horizon"] if r["horizon_h"] == 1)["temperature_c"]
    assert row["n"] == ok.height
    assert row["transformer"] == pytest.approx((ok["err"] - ok["pred_err"]).abs().mean(), rel=1e-5)
    assert row["wn2"] == pytest.approx((ok["err"] - ok["h"]).abs().mean(), rel=1e-5)
    assert row["raw"] == pytest.approx(ok["err"].abs().mean(), rel=1e-5)
    assert row["wn2"] < row["transformer"] < row["raw"]
    # every number is finite or null, and the whole thing is JSON (what the Dict and the API carry)
    def finite(x):
        if isinstance(x, dict):
            return all(finite(v) for v in x.values())
        if isinstance(x, list):
            return all(finite(v) for v in x)
        return not isinstance(x, float) or math.isfinite(x)
    assert finite(e) and json.loads(json.dumps(e, allow_nan=False)) == e
    st = e["wn2:station:1000"]
    assert st["station_id"] == "1000" and len(st["test_by_horizon"]) == 4


def test_refresh(setup, tmp_path):
    """The daily refresh writes the saved entries back, and refuses a file that is not them."""
    models_dir, report, _, _ = setup
    entries = de.build_entries(models_dir, report)
    saved = tmp_path / "dashboard.json"
    saved.write_text(json.dumps(entries, allow_nan=False))
    cache = {"station:1000": {"live": True}}
    assert dashboard_refresh.refresh(saved, cache) == len(entries)
    assert cache["wn2"] == entries["wn2"] and cache["station:1000"] == {"live": True}  # live keys untouched
    assert dashboard_refresh.refresh(tmp_path / "missing.json", {}) == 0
    (tmp_path / "other.json").write_text(json.dumps({"stations": []}))
    with pytest.raises(ValueError, match="no 'wn2' entry"):
        dashboard_refresh.refresh(tmp_path / "other.json", {})


def test_refresh_needs_only_the_standard_library():
    """It runs in a slim image without polars or numpy (the first deploy failed on exactly that)."""
    import subprocess
    import sys

    code = ("import sys; import forecast_correction.wn2.dashboard_refresh; "
            "print(sorted(m for m in sys.modules if m.split('.')[0] in ('polars', 'numpy', 'torch', 'jax')))")
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "[]"

