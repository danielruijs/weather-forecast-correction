"""Tabular inputs shared by XGBoost and TabPFN: the feature columns in a fixed order, as float32."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl

from forecast_correction.features.builder import tabular_feature_columns


def feature_columns(table: pl.DataFrame, include_station_id: bool = False) -> list[str]:
    cols = tabular_feature_columns(table)
    return ["station_id", *cols] if include_station_id else cols


def matrix(table: pl.DataFrame, columns: Sequence[str]) -> np.ndarray:
    """``(n, len(columns))`` float32, NaN where null. Raises if a column is missing, so a model is
    never fed features in a different order than it was trained on."""
    missing = [c for c in columns if c not in table.columns]
    if missing:
        raise KeyError(f"feature columns missing: {missing[:5]}{'…' if len(missing) > 5 else ''}")
    return table.select(pl.col(c).cast(pl.Float32) for c in columns).to_numpy().astype(np.float32, copy=False)
