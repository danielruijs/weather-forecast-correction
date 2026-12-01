"""The common prediction format every model emits, and the evaluation metrics (plan §8).

A model's ``predict`` returns an ``(n, 8)`` array of predicted errors in ``LABELS`` order. ``to_predictions``
turns it into **long rows**, one per sample x variable x horizon:

| column | meaning |
|---|---|
| ``model`` | model name, e.g. ``xgboost`` |
| ``station_id``, ``issue_time`` | the sample |
| ``variable`` | ``t2m`` (°C) or ``precip`` (mm/h) |
| ``horizon_h`` | 1, 6, 12 or 24 |
| ``target_time`` | ``issue_time + horizon_h`` |
| ``forecast`` | raw MEPS value at the target hour (``fc_{var}_{h}h``) |
| ``pred_err`` | predicted error, observed − forecast; null when the model has no prediction |
| ``corrected`` | ``forecast + pred_err``; precipitation is clipped at 0 mm |
| ``err`` | actual error (the label), null when unknown or live |
| ``observed`` | ``forecast + err``, null when unknown |

Metrics compare ``pred_err`` with ``err`` (the plan's "MAE against the actual error").
"""

from __future__ import annotations

import numpy as np
import polars as pl

from forecast_correction.features.builder import HORIZONS, LABELS, TARGET_VARS, Features

WET_MM = 0.1  # an hour is wet when observed or forecast precipitation exceeds this (plan §8)

PREDICTION_SCHEMA = {
    "model": pl.String,
    "station_id": pl.Int64,
    "issue_time": pl.Datetime("us", "UTC"),
    "variable": pl.String,
    "horizon_h": pl.Int8,
    "target_time": pl.Datetime("us", "UTC"),
    "forecast": pl.Float32,
    "pred_err": pl.Float32,
    "corrected": pl.Float32,
    "err": pl.Float32,
    "observed": pl.Float32,
}

# (variable, horizon) of each column of a model's output, in LABELS order
OUTPUTS = tuple((v, h) for v in TARGET_VARS for h in HORIZONS)
assert tuple(f"err_{v}_{h}h" for v, h in OUTPUTS) == LABELS


def to_predictions(f: Features, pred: np.ndarray, model: str) -> pl.DataFrame:
    """Long prediction rows for ``pred`` (shape ``(n, 8)``, ``LABELS`` order)."""
    pred = np.asarray(pred, dtype=np.float32)
    if pred.shape != (f.table.height, len(LABELS)):
        raise ValueError(f"expected predictions of shape {(f.table.height, len(LABELS))}, got {pred.shape}")
    t = f.table
    has_labels = set(LABELS) <= set(t.columns)
    parts = []
    for j, (v, h) in enumerate(OUTPUTS):
        err = pl.col(f"err_{v}_{h}h") if has_labels else pl.lit(None, pl.Float32)
        corrected = pl.col("forecast") + pl.col("pred_err")
        if v == "precip":
            corrected = corrected.clip(lower_bound=0.0)
        parts.append(
            t.select(
                pl.lit(model).alias("model"),
                "station_id",
                "issue_time",
                pl.lit(v).alias("variable"),
                pl.lit(h, pl.Int8).alias("horizon_h"),
                pl.col(f"target_time_{h}h").alias("target_time"),
                pl.col(f"fc_{v}_{h}h").alias("forecast"),
                pl.Series("pred_err", pred[:, j]).fill_nan(None),  # "no prediction" is null, never NaN
                err.alias("err"),
            ).with_columns(corrected.alias("corrected"), (pl.col("forecast") + pl.col("err")).alias("observed"))
        )
    return pl.concat(parts).select(pl.col(c).cast(d) for c, d in PREDICTION_SCHEMA.items())


def metrics(pred: pl.DataFrame, by: tuple[str, ...] = ("model", "variable", "horizon_h")) -> pl.DataFrame:
    """MAE/RMSE of the predicted error, the same for raw MEPS (predicting 0), and for precipitation
    the wet-hour MAE/RMSE and the rain/no-rain hit rate. Rows without a known error or without a
    prediction (null or NaN) are skipped; ``n`` says how many were scored."""
    known = [pl.col(c).is_not_null() & pl.col(c).is_not_nan() for c in ("err", "pred_err", "forecast")]
    p = pred.filter(pl.all_horizontal(known))
    resid = pl.col("err") - pl.col("pred_err")
    wet = (pl.col("observed") > WET_MM) | (pl.col("forecast") > WET_MM)
    rain_obs = pl.col("observed") > WET_MM
    out = (
        p.group_by(by)
        .agg(
            n=pl.len(),
            mae=resid.abs().mean(),
            rmse=(resid**2).mean().sqrt(),
            mae_raw=pl.col("err").abs().mean(),
            rmse_raw=(pl.col("err") ** 2).mean().sqrt(),
            n_wet=wet.sum(),
            mae_wet=resid.abs().filter(wet).mean(),
            rmse_wet=(resid**2).filter(wet).mean().sqrt(),
            mae_wet_raw=pl.col("err").abs().filter(wet).mean(),
            hit_rate=((pl.col("corrected") > WET_MM) == rain_obs).mean(),
            hit_rate_raw=((pl.col("forecast") > WET_MM) == rain_obs).mean(),
        )
        .with_columns(skill=1 - pl.col("mae") / pl.col("mae_raw"))
        .sort(by)
    )
    # wet-hour metrics and hit rate only mean something for precipitation
    precip_only = ["n_wet", "mae_wet", "rmse_wet", "mae_wet_raw", "hit_rate", "hit_rate_raw"]
    if "variable" in by:
        out = out.with_columns(pl.when(pl.col("variable") == "precip").then(pl.col(c)).alias(c) for c in precip_only)
    return out


def summary_table(m: pl.DataFrame) -> str:
    """Compact text view of ``metrics`` for logs."""
    cols = [c for c in ("model", "variable", "horizon_h", "n", "mae", "mae_raw", "skill", "mae_wet", "hit_rate") if c in m.columns]
    with pl.Config(tbl_rows=100, tbl_cols=20, float_precision=3, tbl_hide_dataframe_shape=True):
        return str(m.select(cols))
