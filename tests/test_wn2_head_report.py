"""The WN2 head report (#17): ranking with the selection rule, head − control per seed, markdown."""

import json

import numpy as np
import polars as pl
import pytest

from forecast_correction.features.builder import LABELS
from forecast_correction.models.predictions import to_predictions
from forecast_correction.wn2 import head_report

# noise of each run's prediction around the true error, in units of that output's spread: smaller = better
NOISE = {"raw": None, "rolling_bias": 2.0, "xgboost": 0.9, "lstm": 0.7, "transformer": 0.6,
         "wn2_head_s0": 0.4, "wn2_head_s1": 0.45, "wn2_ctrl_s0": 0.6, "wn2_ctrl_s1": 0.62,
         "wn2_pca16_s0": 0.65, "wn2_pca16_s1": 0.7}


@pytest.fixture
def models_dir(tmp_path):
    from conftest import make_fake_features

    f = make_fake_features(n_stations=3, days=10)
    y = f.table.select(pl.col(LABELS).cast(pl.Float32)).to_numpy()
    rng = np.random.default_rng(0)
    runs = {**head_report.CORE, **head_report.WN2, **head_report.PCA}
    for label, rel in runs.items():
        d = tmp_path / rel
        d.mkdir(parents=True)
        for split in ("val", "test"):
            spread = np.nanstd(y, axis=0)  # per output: precipitation errors are small, t2m ones large
            pred = (np.zeros_like(y) if NOISE[label] is None
                    else np.nan_to_num(y) + NOISE[label] * spread * rng.normal(size=y.shape).astype(np.float32))
            to_predictions(f, pred, label).write_parquet(d / f"predictions_{split}.parquet")
    return tmp_path


def test_report(models_dir, tmp_path):
    r = head_report.report(tmp_path / "out", models_dir)
    for split in ("val", "test"):
        order = [x["model"] for x in r[split]["ranking"]]
        assert order[:2] == ["wn2_head_s0", "wn2_head_s1"] and order.index("raw") > order.index("xgboost")
        e = r[split]["effect_of_latents"]
        assert all(d > 0 for d in e["head_minus_control"]) and e["mean"] > max(e["seed_spread_head"], e["seed_spread_control"])
        assert {x["model"] for x in r[split]["per_output"]} == set(NOISE)
        assert all(d < 0 for d in r[split]["effect_of_pca16_latents"]["head_minus_control"])  # PCA arm noisier here
    assert json.loads((tmp_path / "out" / "report.json").read_text())["runs"]["transformer"] == "transformer/v1"
    md = (tmp_path / "out" / "report.md").read_text()
    assert "Validation" in md and "| 1 | wn2_head_s0 |" in md and "t2m +24 h" in md and "16 principal components" in md


def test_effect():
    s = {"wn2_head_s0": 0.26, "wn2_head_s1": 0.25, "wn2_ctrl_s0": 0.245, "wn2_ctrl_s1": 0.246}
    e = head_report.effect(s)
    assert e["head_minus_control"] == pytest.approx([0.015, 0.004]) and e["mean"] == pytest.approx(0.0095)
    assert e["seed_spread_head"] == pytest.approx(0.01) and e["seed_spread_control"] == pytest.approx(0.001)


def test_markdown_shows_a_missing_cell_as_a_dash():
    per = [{"model": m, "variable": "t2m", "horizon_h": 1, "n": 1, "mae": 0.5, "mae_raw": 1.0, "skill": 0.5, "skill_rmse": 0.4}
           for m in ("transformer", "wn2_head_s0")]
    per.append({"model": "transformer", "variable": "t2m", "horizon_h": 6, "n": 1, "mae": 0.9, "mae_raw": 1.2, "skill": 0.2, "skill_rmse": 0.2})
    split = {"ranking": [{"model": "transformer", "score": 0.25, "n": 1}],
             "effect_of_latents": {"head_minus_control": [0.0, 0.0], "mean": 0.0, "seed_spread_head": 0.0, "seed_spread_control": 0.0},
             "per_output": per}
    md = head_report.markdown({"val": split, "test": split})
    assert "| t2m +6 h | 0.9000 | – |" in md  # wn2_head_s0 has no +6 h row
