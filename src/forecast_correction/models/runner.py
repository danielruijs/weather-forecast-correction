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
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from forecast_correction.config import DATA_DIR, PROJECT_ROOT
from forecast_correction.features.builder import LABELS, Features
from forecast_correction.models.base import load_model, machine, make_model, measure
from forecast_correction.models.data import Splits, describe, select, subset
from forecast_correction.models.predictions import (
    metrics,
    summary_table,
    to_predictions,
)

log = logging.getLogger(__name__)
MODELS_DIR = DATA_DIR / "models"


def git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


HISTORY_DAYS = 31  # rolling bias: 30-day window + the +24 h horizon


def history_before(features: Features, splits: Splits, split: str) -> Features:
    """The ``HISTORY_DAYS`` of rows just before ``split`` starts, labels unmasked: outcomes a live
    system would know by then, or learn during the split. Each model's own rules decide which of
    them it may use at each issue time."""
    lo, _ = splits.bounds(split)
    t = features.table["issue_time"]
    if lo is None:
        return subset(features, np.zeros(len(t), bool))
    return subset(features, ((t < lo) & (t >= lo - timedelta(days=HISTORY_DAYS))).to_numpy())


def evaluate(model, f: Features, name: str, run_dir: Path, split: str, history: Features | None = None) -> dict[str, Any]:
    """Predict ``f``, write the prediction rows and metrics for ``split``; returns timings and
    metric rows. Timings: the whole split, per sample, and one live hour (all stations at the
    split's last issue time, what the hourly predictor does)."""
    if history is not None:
        if not history.table.height and hasattr(model, "with_history"):
            log.warning("no rows before %s were loaded: %s starts without history (load the month before)", split, name)
        model.set_history(history)
    with measure() as m:
        pred = model.predict(f)
    last = (f.table["issue_time"] == f.table["issue_time"].max()).to_numpy()
    with measure() as live:
        model.predict(subset(f, last))
    timing = {
        **m,
        "samples": f.table.height,
        "ms_per_sample": round(1000 * m["seconds"] / max(f.table.height, 1), 4),
        "live_hour_seconds": live["seconds"],
        "live_hour_samples": int(last.sum()),
    }
    rows = to_predictions(f, pred, name)
    rows.write_parquet(run_dir / f"predictions_{split}.parquet")
    met = metrics(rows)
    met.write_parquet(run_dir / f"metrics_{split}.parquet")
    log.info(
        "%s on %s: %d samples in %.2f s (%.3f ms/sample; one live hour of %d stations %.2f s)\n%s",
        name, split, f.table.height, m["seconds"], timing["ms_per_sample"], timing["live_hour_samples"],
        live["seconds"], summary_table(met),
    )
    return {"predict": timing, "metrics": met.to_dicts()}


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

    train_rows = train.table.height
    fit_m |= {"train_samples": train_rows, "ms_per_train_sample": round(1000 * fit_m["seconds"] / train_rows, 4)}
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
        # scored on every known outcome; the history is the 31 days before validation
        val_all = select(features, splits, "val", mask_labels=False)
        record["val"] = evaluate(reloaded, val_all, model_name, run_dir, "val", history_before(features, splits, "val"))
    (run_dir / "run.json").write_text(json.dumps(record, indent=2, default=str))
    return run_dir


def predict_run(run_dir: Path, features: Features, split: str, splits: Splits | None = None) -> pl.DataFrame:
    """Predict ``split`` with a saved run (its own splits unless given) and store the rows/metrics."""
    record = json.loads((run_dir / "run.json").read_text())
    splits = splits or Splits.from_json(record["splits"])
    f = select(features, splits, split, mask_labels=False)  # evaluation may use every known outcome
    if not f.table.height:
        lo, hi = splits.bounds(split)
        raise ValueError(f"no rows for split {split!r} ({lo} … {hi}) in the loaded data; load the months it covers")
    model = load_model(run_dir / "model")
    result = evaluate(model, f, record["model"], run_dir, split, history_before(features, splits, split))
    record.setdefault("evaluations", {})[split] = result | {"data": describe(f), "splits": splits.to_json()}
    (run_dir / "run.json").write_text(json.dumps(record, indent=2, default=str))
    return pl.read_parquet(run_dir / f"metrics_{split}.parquet")
