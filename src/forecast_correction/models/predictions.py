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

import math

import numpy as np
import polars as pl

from forecast_correction.features.builder import HORIZONS, LABELS, TARGET_VARS, Features

WET_MM = 0.1  # an hour is wet when observed or forecast precipitation exceeds this (plan §8)
COVERAGE = 0.9  # target coverage of the split-conformal intervals (plan §8)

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
    prediction (null or NaN) are skipped; ``n`` says how many were scored.

    - wet hour: observed or raw MEPS precipitation > ``WET_MM``; the same hours for every model, so
      ``mae_wet`` and ``mae_wet_raw`` are comparable. ``n_wet`` is the denominator.
    - ``hit_rate``: share of all ``n`` scored hours where "rain" (> ``WET_MM``) in the corrected
      forecast agrees with the observation, i.e. (hits + correct dry hours) / n.
    - a group with no wet hours gets null ``mae_wet``/``rmse_wet``, never 0 or NaN.
    - when the rows have ``lower``/``upper`` (``add_intervals``): ``coverage`` = share of hours whose
      observation lies inside, ``width`` = mean upper − lower.
    """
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
            rmse_wet_raw=(pl.col("err") ** 2).filter(wet).mean().sqrt(),
            hit_rate=((pl.col("corrected") > WET_MM) == rain_obs).mean(),
            hit_rate_raw=((pl.col("forecast") > WET_MM) == rain_obs).mean(),
            **(
                {
                    "coverage": ((pl.col("observed") >= pl.col("lower")) & (pl.col("observed") <= pl.col("upper"))).mean(),
                    "width": (pl.col("upper") - pl.col("lower")).mean(),
                }
                if {"lower", "upper"} <= set(p.columns)
                else {}
            ),
        )
        .with_columns(skill=1 - pl.col("mae") / pl.col("mae_raw"))
        .sort(by)
    )
    # wet-hour metrics and hit rate only mean something for precipitation
    precip_only = ["n_wet", "mae_wet", "rmse_wet", "mae_wet_raw", "rmse_wet_raw", "hit_rate", "hit_rate_raw"]
    if "variable" in by:
        out = out.with_columns(pl.when(pl.col("variable") == "precip").then(pl.col(c)).alias(c) for c in precip_only)
    return out


def fit_intervals(cal: pl.DataFrame, coverage: float = COVERAGE) -> pl.DataFrame:
    """Split-conformal half-width ``q`` per model x variable x horizon from calibration rows: the
    ceil((n + 1) * coverage)-th smallest |err − pred_err| over the n scored rows. ``q`` is inf when
    n is too small for that rank (so the interval is honest rather than too narrow)."""
    if not 0 < coverage < 1:
        raise ValueError(f"coverage must be between 0 and 1, got {coverage}")
    p = cal.filter(pl.all_horizontal(pl.col(c).is_not_null() & pl.col(c).is_not_nan() for c in ("err", "pred_err")))
    out = []
    for model in p["model"].unique().sort():
        for v, h in OUTPUTS:
            s = p.filter((pl.col("model") == model) & (pl.col("variable") == v) & (pl.col("horizon_h") == h))
            score = (s["err"] - s["pred_err"]).abs().to_numpy()
            n = len(score)
            k = math.ceil(round((n + 1) * coverage, 9))  # round: (9 + 1) * 0.9 must be 9, not 9.000000000000002
            q = float(np.partition(score, k - 1)[k - 1]) if k <= n else math.inf
            out.append({"model": model, "variable": v, "horizon_h": h, "n": n, "q": q})
    return pl.DataFrame(out, schema={"model": pl.String, "variable": pl.String, "horizon_h": pl.Int8, "n": pl.Int64, "q": pl.Float64})


def add_intervals(pred: pl.DataFrame, q: pl.DataFrame) -> pl.DataFrame:
    """Add ``lower``/``upper``: forecast + pred_err ± q. Centred on the unclipped correction (what
    ``q`` was fitted on); precipitation's bounds are clipped at 0 (both, so the interval never
    inverts), which cannot exclude an observation, so coverage is kept. Null where the model has no
    prediction or no ``q``."""
    centre = pl.col("forecast") + pl.col("pred_err")

    def bound(b: pl.Expr) -> pl.Expr:
        return pl.when(pl.col("variable") == "precip").then(b.clip(lower_bound=0.0)).otherwise(b).cast(pl.Float32)

    return (
        pred.join(q.select("model", "variable", "horizon_h", "q"), on=["model", "variable", "horizon_h"], how="left")
        .with_columns(bound(centre - pl.col("q")).alias("lower"), bound(centre + pl.col("q")).alias("upper"))
        .drop("q")
    )


def rank_models(val: pl.DataFrame) -> pl.DataFrame:
    """The model selection rule (plan §6), applied to **validation** rows of every candidate only.

    Rows are scored only where every model has a prediction and the error is known, so all models
    face the same hours (e.g. stations TabPFN has no context for are dropped for everyone). Score =
    mean RMSE skill (1 − RMSE / raw MEPS RMSE) over the 8 outputs, each weighted equally, so °C and
    mm/h are comparable. RMSE, not MAE, because MAE on mostly-dry hours rewards predicting no rain.
    Raw MEPS (``raw``, score 0 by definition) is always in the ranking, so a winner must beat the
    uncorrected forecast; if ``raw`` comes first, no model does. The first row is the winner."""
    key = ["station_id", "issue_time", "variable", "horizon_h"]
    known = pl.all_horizontal(pl.col(c).is_not_null() & pl.col(c).is_not_nan() for c in ("err", "pred_err", "forecast"))
    if val.select("model", *key).is_duplicated().any():
        raise ValueError("duplicate prediction rows (the same model and hour more than once)")
    p = val.filter(known)
    common = p.filter(pl.col("model").n_unique().over(key) == val["model"].n_unique())
    if common.is_empty():
        raise ValueError("no hour where every model has a prediction; check models without predictions")
    ranked = (
        metrics(common)
        .group_by("model")
        .agg(score=(1 - pl.col("rmse") / pl.col("rmse_raw")).mean(), outputs=pl.len(), n=pl.col("n").sum())
        .sort("score", "model", descending=[True, False])
    )
    if not ranked["score"].is_finite().all():
        raise ValueError("score is not finite: raw MEPS has zero error on every common hour of some output")
    if "raw" not in ranked["model"]:
        raw = ranked.head(1).with_columns(model=pl.lit("raw"), score=pl.lit(0.0, ranked["score"].dtype))  # same common hours
        ranked = pl.concat([ranked, raw]).sort("score", "model", descending=[True, False])
    return ranked


def summary_table(m: pl.DataFrame) -> str:
    """Compact text view of ``metrics`` for logs."""
    cols = [c for c in ("model", "variable", "horizon_h", "n", "mae", "mae_raw", "skill", "mae_wet", "hit_rate", "coverage", "width") if c in m.columns]
    with pl.Config(tbl_rows=100, tbl_cols=20, float_precision=3, tbl_hide_dataframe_shape=True):
        return str(m.select(cols))
