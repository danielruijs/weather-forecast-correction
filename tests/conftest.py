"""Synthetic features with the real schema (taken from the committed example), for model tests."""

import os

# On macOS, torch and xgboost each bring their own OpenMP runtime; training a torch model and then
# XGBoost in one process deadlocks in libomp (`pytest -m fit` hangs at the xgboost test). One thread
# avoids it. Must be set before torch or xgboost is imported; an explicit value is kept.
os.environ.setdefault("OMP_NUM_THREADS", "1")

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from forecast_correction.features.builder import (
    HORIZONS,
    LABELS,
    SEQ_CHANNELS,
    Features,
)
from forecast_correction.models.data import EXAMPLE_STEM


def make_fake_features(n_stations: int = 3, days: int = 12, seed: int = 0, start=datetime(2025, 3, 1, tzinfo=UTC)) -> Features:
    """Every hour x station; float features ~ N(0, 1) with some gaps; labels depend on a few features
    (so a model can learn something) plus noise; precipitation labels are often exactly 0."""
    schema = pl.read_parquet_schema(f"{EXAMPLE_STEM}.parquet")
    rng = np.random.default_rng(seed)
    times = pl.datetime_range(start, start + timedelta(days=days) - timedelta(hours=1), "1h", eager=True, time_zone="UTC")
    base = (
        pl.DataFrame({"issue_time": times})
        .join(pl.DataFrame({"station_id": [1000 + i for i in range(n_stations)]}), how="cross")
        .sort("issue_time", "station_id")
    )
    n = base.height
    cols = {}
    for c, dtype in schema.items():
        if c in ("issue_time", "station_id") or c in LABELS:
            continue
        if c == "run_time":
            cols[c] = base["issue_time"].dt.truncate("6h") - timedelta(hours=6)
        elif c.startswith("target_time_"):
            cols[c] = base["issue_time"] + timedelta(hours=int(c.split("_")[2][:-1]))
        elif c == "grid":
            cols[c] = pl.Series(c, ["g"] * n)
        elif dtype == pl.Int16:
            cols[c] = pl.Series(c, rng.integers(3, 40, n), dtype=pl.Int16)
        else:
            v = rng.normal(size=n).astype(np.float32)
            v[rng.random(n) < 0.03] = np.nan
            cols[c] = pl.Series(c, v, dtype=dtype).fill_nan(None)
    t = base.with_columns(**cols)
    # station-constant position
    t = t.with_columns(lat=59.0 + (pl.col("station_id") - 1000) * 1.0, lon=18.0, elevation=40.0 + (pl.col("station_id") - 1000) * 10.0)
    labels = {}
    for h in HORIZONS:
        cur = t["cur_err_t2m"].fill_null(0).to_numpy()
        fc = t[f"fc_t2m_{h}h"].fill_null(0).to_numpy()
        labels[f"err_t2m_{h}h"] = (0.8 * cur - 0.3 * fc + 0.1 * rng.normal(size=n)).astype(np.float32)
        p = np.maximum(0, t[f"fc_precip_{h}h"].fill_null(0).to_numpy()) * 0.5
        labels[f"err_precip_{h}h"] = np.where(rng.random(n) < 0.6, 0.0, p - 0.2 + 0.1 * rng.normal(size=n)).astype(np.float32)
    t = t.with_columns(pl.Series(k, labels[k]) for k in LABELS)
    t = t.select(*schema.keys())
    seq = rng.normal(size=(n, 24, len(SEQ_CHANNELS))).astype(np.float32)
    seq[rng.random(seq.shape) < 0.05] = np.nan
    return Features(t, seq)


@pytest.fixture
def fake_features():
    return make_fake_features
