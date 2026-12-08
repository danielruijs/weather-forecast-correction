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
from forecast_correction.models.predictions import add_intervals, to_predictions

HISTORY = timedelta(hours=24)  # recent_history: issued forecasts whose target lies in the last 24 h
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


def newest_published(models_dir: Path = MODELS_DIR) -> Path:
    found = sorted(models_dir.glob("comparison/*/published_model.json"))  # comparison ids are UTC timestamps
    if not found:
        raise FileNotFoundError(f"no published_model.json under {models_dir / 'comparison'}")
    return found[-1]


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


def issue_hour(t: datetime, root: Path = PREDICTIONS_DIR, models_dir: Path = MODELS_DIR) -> dict:
    """Issue and archive hour ``t``, then attach the observations that arrived for the last 48 h of issues."""
    t = t.astimezone(UTC).replace(minute=0, second=0, microsecond=0)
    published = newest_published(models_dir)
    bundle = load_bundle(published, models_dir)
    rows = issue(build_live(t, bundle.stations), bundle)
    written = archive(rows, root)
    start = t - HISTORY - timedelta(hours=max(HORIZONS))
    found = verify(root, load_observations(start, t), start, t)
    return {"issue_time": t.isoformat(), "model": f"{bundle.name}-{bundle.version}", "published": str(published),
            "stations": rows["station_id"].n_unique(), "written": written, "observations": found}


# --- dashboard cache -------------------------------------------------------------------------


def _num(x: float | None) -> float | None:
    return None if x is None or not math.isfinite(x) else round(float(x), 2)  # JSON has no inf/NaN


def _iso(t: datetime) -> str:
    return t.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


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


def cache_entries(current: pl.DataFrame, history: pl.DataFrame, stations: pl.DataFrame) -> dict[str, object]:
    """``station:<id>`` for every station in ``current`` (one issue hour) and the ``stations`` list."""
    forecasts, past = _items(current, False), _items(history, True)
    issued_at, version = _iso(current["issue_time"][0]), f"{current['model'][0]}-{current['model_version'][0]}"
    entries: dict[str, object] = {
        f"station:{s}": {"station_id": str(s), "issued_at": issued_at, "model_version": version, "forecasts": fs, "recent_history": past.get(s, [])}
        for s, fs in forecasts.items()
    }
    listed = stations.filter(pl.col("station_id").is_in(list(forecasts))).sort("name")
    entries["stations"] = [{"station_id": str(r["station_id"]), "name": r["name"], "lat": r["lat"], "lon": r["lon"]} for r in listed.iter_rows(named=True)]
    return entries


def latest_entries(stations: pl.DataFrame, root: Path = PREDICTIONS_DIR) -> dict[str, object]:
    """Cache entries from the archive: the newest issued hour, plus every issued forecast whose target lies
    in the 24 h up to it, with its observation where verified."""
    newest = max((root / "issued").glob("*/*/*/*Z.parquet"), default=None)
    if newest is None:
        raise FileNotFoundError(f"nothing issued under {root / 'issued'}")
    current = pl.read_parquet(newest)
    latest = current["issue_time"][0]
    parts = []
    for t, path in _issued_files(root, latest - HISTORY - timedelta(hours=max(HORIZONS)), latest - timedelta(hours=1)):
        rows = pl.read_parquet(path)
        v = issue_path(root, t, "verified")
        rows = rows.join(pl.read_parquet(v), on=KEY, how="left") if v.exists() else rows.with_columns(observed=pl.lit(None, pl.Float32))
        parts.append(rows.filter(pl.col("target_time").is_between(latest - HISTORY, latest, closed="right")))
    history = pl.concat(parts) if parts else current.clear().with_columns(observed=pl.lit(None, pl.Float32))
    return cache_entries(current, history, stations)
