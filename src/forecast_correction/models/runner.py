"""Fit, save, reload and evaluate one model on the chronological splits; the building block for the
experiment runner (#12).

A run directory ``data/models/{model}/{run_id}/`` holds::

    model/                       the saved model (reloadable with ``load_model``)
    run.json                     config, splits, data description, fit facts, runtime/memory, metrics
    predictions_{split}.parquet  common prediction rows (see predictions.py)
    metrics_{split}.parquet      metrics per variable x horizon
"""

from __future__ import annotations

import json
import logging
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from forecast_correction.config import DATA_DIR, PROJECT_ROOT
from forecast_correction.features.builder import LABELS, Features
from forecast_correction.models.base import load_model, machine, make_model, measure
from forecast_correction.models.data import Splits, describe, select
from forecast_correction.models.predictions import metrics, summary_table, to_predictions

log = logging.getLogger(__name__)
MODELS_DIR = DATA_DIR / "models"


def git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def evaluate(model, f: Features, name: str, run_dir: Path, split: str) -> dict[str, Any]:
    """Predict ``f``, write the prediction rows and metrics for ``split``; returns metric rows."""
    with measure() as m:
        pred = model.predict(f)
    rows = to_predictions(f, pred, name)
    rows.write_parquet(run_dir / f"predictions_{split}.parquet")
    met = metrics(rows)
    met.write_parquet(run_dir / f"metrics_{split}.parquet")
    log.info("%s on %s (%d samples, %.1f s):\n%s", name, split, f.table.height, m["seconds"], summary_table(met))
    return {"predict": m, "metrics": met.to_dicts()}


def fit_run(
    model_name: str,
    features: Features,
    splits: Splits,
    params: dict[str, Any] | None = None,
    out_root: Path = MODELS_DIR,
    run_id: str | None = None,
    data_args: dict[str, Any] | None = None,
) -> Path:
    """Fit on train (tuning/early stopping on val), save, **reload**, and evaluate the reloaded model
    on the validation split. Returns the run directory."""
    train = select(features, splits, "train")
    val = select(features, splits, "val")
    if not train.table.height:
        raise ValueError(f"empty training split for {splits}")
    run_id = run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = out_root / model_name / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    model = make_model(model_name, **(params or {}))
    log.info("fitting %s on %d rows (val %d) → %s", model_name, train.table.height, val.table.height, run_dir)
    with measure() as fit_m:
        info = model.fit(train, val if val.table.height else None)
    model.save(run_dir / "model")
    reloaded = load_model(run_dir / "model")

    record: dict[str, Any] = {
        "model": model_name,
        "run_id": run_id,
        "created": datetime.now(UTC).isoformat(),
        "git_commit": git_commit(),
        "labels": list(LABELS),
        "config": json.loads((run_dir / "model" / "model.json").read_text())["config"],
        "splits": splits.to_json(),
        "data": {"args": data_args or {}, "train": describe(train), "val": describe(val)},
        "fit": fit_m,
        "fit_info": info,
        "machine": machine(),
    }
    if val.table.height:
        record["val"] = evaluate(reloaded, val, model_name, run_dir, "val")
    (run_dir / "run.json").write_text(json.dumps(record, indent=2, default=str))
    return run_dir


def predict_run(run_dir: Path, features: Features, split: str, splits: Splits | None = None) -> pl.DataFrame:
    """Predict ``split`` with a saved run (its own splits unless given) and store the rows/metrics."""
    record = json.loads((run_dir / "run.json").read_text())
    splits = splits or Splits.from_json(record["splits"])
    f = select(features, splits, split, mask_labels=False)  # evaluation may use every known outcome
    model = load_model(run_dir / "model")
    result = evaluate(model, f, record["model"], run_dir, split)
    record.setdefault("evaluations", {})[split] = result | {"data": describe(f), "splits": splits.to_json()}
    (run_dir / "run.json").write_text(json.dumps(record, indent=2, default=str))
    return pl.read_parquet(run_dir / f"metrics_{split}.parquet")
