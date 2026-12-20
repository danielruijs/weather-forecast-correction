"""Hourly forecast issue (#13): live features → published model → predictions archive → dashboard cache.

For issue hour ``t`` (run by ``modal_app.predict`` after each hourly data update)::

    build_live(t) → model.predict → add_intervals → issued/YYYY/MM/DD/HHZ.parquet   written once, never replaced
    observations at the targets                   → verified/YYYY/MM/DD/HHZ.parquet  rewritten as outcomes arrive
    newest issued hour + targets of the last 24 h → cache entries (contract in dashboard.py)

The model is the newest ``published_model.json`` under ``MODELS_DIR/comparison`` (weights and 90 % interval
half-widths), so publishing a new model (#12) changes the forecasts from the next hour on. Replaying an hour
keeps the forecast first issued, and the cache is built from the archive, never from the replayed rows.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from forecast_correction.config import MODELS_DIR, PREDICTIONS_DIR
from forecast_correction.features.builder import HORIZONS, SEQ_CHANNELS, TARGET_VARS, Features, build_live
from forecast_correction.features.sources import load_observations
from forecast_correction.models.base import Model, load_model
from forecast_correction.models.predictions import add_intervals, metrics, to_predictions

HISTORY = timedelta(hours=24)  # recent_history: issued forecasts whose target lies in the last 24 h
PERFORMANCE = timedelta(days=7)  # performance and timeline: forecasts verified over the last 7 days
VAR_KEYS = {"t2m": "temperature_c", "precip": "precipitation_mm_h"}
KEY = ["station_id", "issue_time", "variable", "horizon_h"]
OBS_CHANNELS = [i for i, c in enumerate(SEQ_CHANNELS) if c.startswith("obs_")]


@dataclass
class Bundle:
    """A published model: weights, name, version and the conformal half-widths ``q`` per output."""

    model: Model
    name: str
    version: str
    stations: list[int] | None
    q: pl.DataFrame


def newest_published(models_dir: Path = MODELS_DIR, monthly: bool = True) -> Path:
    """The active model: the newest monthly retrain (#15) of the newest comparison, else (or with ``monthly``
    False) that comparison's own ``published_model.json``."""
    found = sorted(models_dir.glob("comparison/*/published_model.json"))  # comparison ids are UTC timestamps
    if not found:
        raise FileNotFoundError(f"no published_model.json under {models_dir / 'comparison'}")
    # a retrain's record only appears once it is complete, so a failed retrain leaves the previous one active
    retrains = sorted(found[-1].parent.glob("monthly/*/published_model.json")) if monthly else []
    return (retrains or found)[-1]


def load_bundle(published: Path, models_dir: Path = MODELS_DIR) -> Bundle:
    p = json.loads(published.read_text())
    # p["weights"] is the path inside the training container; the run sits at models/{model}/{version} on any mount
    weights = models_dir / p["model"] / p["version"] / "model"
    q = pl.DataFrame(p["intervals"]).select("model", "variable", pl.col("horizon_h").cast(pl.Int8), "q")
    return Bundle(load_model(weights), p["model"], p["version"], p.get("stations"), q)  # older records have no stations: all


def issue(f: Features, bundle: Bundle) -> pl.DataFrame:
    """Prediction rows with intervals, source run and model version for the eligible stations: those with
    at least one observation in the 24 h history (a station that stopped reporting gets no forecast)."""
    if f.table["issue_time"].n_unique() != 1:
        raise ValueError("expected the features of one issue hour")
    reporting = np.isfinite(f.seq[:, :, OBS_CHANNELS]).any(axis=(1, 2))
    eligible = f.table.filter(pl.Series(reporting)).select("station_id", "issue_time", "run_time")
    rows = add_intervals(to_predictions(f, bundle.model.predict(f), bundle.name), bundle.q)
    return (
        rows.join(eligible, on=["station_id", "issue_time"])
        .filter(pl.col("forecast").is_not_null() & pl.col("pred_err").is_not_null())
        .drop("err", "observed")
        .with_columns(model_version=pl.lit(bundle.version))
        .sort(KEY)
    )


def issue_path(root: Path, t: datetime, kind: str = "issued") -> Path:
    return root / kind / f"{t:%Y/%m/%d/%H}Z.parquet"


def _write(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.write_parquet(tmp)
    tmp.replace(path)  # a crash never leaves a half-written file


def archive(rows: pl.DataFrame, root: Path = PREDICTIONS_DIR) -> bool:
    """Write the issued rows once; False (and nothing written) when the hour was issued before."""
    if rows.is_empty():
        raise ValueError("no eligible station to issue a forecast for")
    path = issue_path(root, rows["issue_time"][0])
    if path.exists():
        return False
    _write(rows, path)
    return True


def _issued_files(root: Path, start: datetime, end: datetime) -> list[tuple[datetime, Path]]:
    times = pl.datetime_range(start, end, "1h", eager=True, time_zone="UTC")
    return [(t, p) for t in times if (p := issue_path(root, t)).exists()]


def verify(root: Path, obs: pl.DataFrame, start: datetime, end: datetime) -> int:
    """For every hour issued in [start, end], write its keys with the observation at the target (null until
    it arrives) to ``verified/``. The issued file is never touched. Returns the observations found."""
    observed = obs.unpivot(index=["station_id", "time"], on=list(TARGET_VARS), variable_name="variable", value_name="observed")
    observed = observed.drop_nulls("observed").rename({"time": "target_time"})
    found = 0
    for t, path in _issued_files(root, start, end):
        rows = pl.read_parquet(path, columns=[*KEY, "target_time"])
        v = rows.join(observed, on=["station_id", "target_time", "variable"], how="left").select(*KEY, pl.col("observed").cast(pl.Float32))
        _write(v, issue_path(root, t, "verified"))
        found += v["observed"].is_not_null().sum()
    return found


def as_utc(t: datetime) -> datetime:
    """``t`` in UTC; a time without a timezone is taken as UTC (``astimezone`` would read it as the machine's local
    time, so a replay on a laptop in CET would issue the hour before)."""
    return t.replace(tzinfo=UTC) if t.tzinfo is None else t.astimezone(UTC)


def issue_hour(t: datetime, root: Path = PREDICTIONS_DIR, models_dir: Path = MODELS_DIR) -> dict:
    """Issue and archive hour ``t``, then attach the observations that arrived for the last 48 h of issues."""
    t = as_utc(t).replace(minute=0, second=0, microsecond=0)
    published = newest_published(models_dir)
    bundle = load_bundle(published, models_dir)
    rows = issue(build_live(t, bundle.stations), bundle)
    written = archive(rows, root)
    start = t - HISTORY - timedelta(hours=max(HORIZONS))
    found = verify(root, load_observations(start, t), start, t)
    return {"issue_time": t.isoformat(), "model": f"{bundle.name}-{bundle.version}", "published": str(published),
            "stations": rows["station_id"].n_unique(), "written": written, "observations": found}


# --- dashboard cache -------------------------------------------------------------------------


def _num(x: float | None, digits: int = 2) -> float | None:
    return None if x is None or not math.isfinite(x) else round(float(x), digits)  # JSON has no inf/NaN


def _iso(t: datetime) -> str:
    return as_utc(t).strftime("%Y-%m-%dT%H:%M:%SZ")


def _items(rows: pl.DataFrame, history: bool) -> dict[int, list[dict]]:
    """One item per station x issue hour x horizon, both variables in it (null values if a row is missing)."""
    items: dict[tuple, dict] = {}
    for r in rows.sort(KEY).iter_rows(named=True):
        item = items.setdefault(
            (r["station_id"], r["issue_time"], r["horizon_h"]),
            {**({"issued_at": _iso(r["issue_time"])} if history else {}), "target_at": _iso(r["target_time"]), "horizon_h": r["horizon_h"]},
        )
        lo, hi = _num(r["lower"]), _num(r["upper"])
        v = {"raw": _num(r["forecast"]), "corrected": _num(r["corrected"]), "interval_90": [lo, hi] if lo is not None and hi is not None else None}
        if history:
            v["observed"] = _num(r["observed"])
        item[VAR_KEYS[r["variable"]]] = v
    out: dict[int, list[dict]] = {}
    for (station, *_), item in items.items():
        for k in VAR_KEYS.values():
            item.setdefault(k, {"raw": None, "corrected": None, "interval_90": None, **({"observed": None} if history else {})})
        out.setdefault(station, []).append(item)
    return out


def _performance(rows: pl.DataFrame, by: tuple[str, ...]) -> pl.DataFrame:
    """``metrics`` over the verified rows: MAE of raw MEPS (``mae_raw``) and of the corrected forecast (``mae``),
    and how often the observation fell inside the 90 % interval (``coverage``)."""
    return metrics(rows.with_columns(err=pl.col("observed") - pl.col("forecast")), by=by)


def _by_horizon(m: pl.DataFrame) -> list[dict]:
    out: dict[int, dict] = {}
    for r in m.iter_rows(named=True):
        item = out.setdefault(r["horizon_h"], {"horizon_h": r["horizon_h"]})
        item[VAR_KEYS[r["variable"]]] = {"n": r["n"], "mae_raw": _num(r["mae_raw"], 3), "mae_corrected": _num(r["mae"], 3), "coverage": _num(r["coverage"], 3)}
    return [out[h] for h in sorted(out)]


def cache_entries(current: pl.DataFrame, history: pl.DataFrame, stations: pl.DataFrame, week: pl.DataFrame | None = None) -> dict[str, object]:
    """``station:<id>`` for every station in ``current`` (one issue hour), the ``stations`` list and the all-station
    ``performance``. ``week``: archived rows with targets in the performance window (scored where observed)."""
    week = history.clear() if week is None else week
    forecasts, past = _items(current, False), _items(history, True)
    timeline = _items(week.filter(pl.col("horizon_h") == 1), True)
    station_perf = _performance(week, ("station_id", "variable", "horizon_h"))
    issued_at, version = _iso(current["issue_time"][0]), f"{current['model'][0]}-{current['model_version'][0]}"
    days = PERFORMANCE.days
    entries: dict[str, object] = {
        f"station:{s}": {
            "station_id": str(s), "issued_at": issued_at, "model_version": version, "forecasts": fs,
            "recent_history": past.get(s, []),
            "performance": {"days": days, "by_horizon": _by_horizon(station_perf.filter(pl.col("station_id") == s))},
            "timeline": timeline.get(s, []),
        }
        for s, fs in forecasts.items()
    }
    listed = stations.filter(pl.col("station_id").is_in(list(forecasts))).sort("name")
    entries["stations"] = [
        {"station_id": str(r["station_id"]), "name": r["name"], "lat": r["lat"], "lon": r["lon"],
         "corrected_temperature_c": {str(f["horizon_h"]): f["temperature_c"]["corrected"] for f in forecasts[r["station_id"]]}}
        for r in listed.iter_rows(named=True)
    ]
    scored = week.filter(pl.col("observed").is_not_null())
    entries["performance"] = {"days": days, "stations": scored["station_id"].n_unique(), "by_horizon": _by_horizon(_performance(week, ("variable", "horizon_h")))}
    return entries


def _archived(root: Path, start: datetime, end: datetime, like: pl.DataFrame) -> pl.DataFrame:
    """Issued rows of the hours in [start, end] with their observation (null until verified)."""
    parts = []
    for t, path in _issued_files(root, start, end):
        rows = pl.read_parquet(path)
        v = issue_path(root, t, "verified")
        parts.append(rows.join(pl.read_parquet(v), on=KEY, how="left") if v.exists() else rows.with_columns(observed=pl.lit(None, pl.Float32)))
    return pl.concat(parts) if parts else like.clear().with_columns(observed=pl.lit(None, pl.Float32))


def latest_entries(stations: pl.DataFrame, root: Path = PREDICTIONS_DIR) -> dict[str, object]:
    """Cache entries from the archive: the newest issued hour; every issued forecast whose target lies in the
    24 h up to it (with its observation where verified); and the forecasts verified over the 7 days up to it."""
    newest = max((root / "issued").glob("*/*/*/*Z.parquet"), default=None)
    if newest is None:
        raise FileNotFoundError(f"nothing issued under {root / 'issued'}")
    current = pl.read_parquet(newest)
    latest = current["issue_time"][0]
    rows = _archived(root, latest - PERFORMANCE - timedelta(hours=max(HORIZONS)), latest - timedelta(hours=1), current)
    rows = rows.filter(pl.col("target_time") <= latest)
    history = rows.filter(pl.col("target_time") > latest - HISTORY)
    week = rows.filter(pl.col("target_time") > latest - PERFORMANCE)
    return cache_entries(current, history, stations, week)
