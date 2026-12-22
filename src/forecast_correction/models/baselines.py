"""Baselines (#6): raw MEPS, the last error and the 30-day rolling bias.

**Raw MEPS** predicts a zero error, so its corrected forecast is the MEPS forecast itself.

**Last error** predicts that MEPS stays as wrong as it was at the newest observed hour (``cur_err_t2m``), at
every horizon: what a fresh station reading gives without a model. Temperature only: rain starts and stops, so
precipitation is left as raw MEPS, and so is temperature when that hour has no observation.

**Rolling bias** predicts, for station s, variable v, horizon h and issue time t, the mean of the
error ``err_{v}_{h}h`` over earlier issue times at the same UTC hour of day in the preceding 30 days,
using only outcomes already known at t:

- the outcome of issue time ``u`` at horizon h is observed at ``u + h`` and published one hour later
  (``OBS_DELAY_H``), so it may be used when ``u + h + 1 h <= t``;
- same hour of day: ``u = t − k·24 h`` with ``k <= 30`` and ``k·24 >= h + 1``, i.e. k = 1 … 30 for
  h = 1, 6, 12 and k = 2 … 30 for h = 24 (yesterday's +24 h outcome is observed only at t itself).

**Fallback** when none of those days has a known error: the mean error over *all* hours u in the
preceding 30 days whose outcome is known (``t − 720 h <= u <= t − h − 1 h``); if there is none either,
0 (= raw MEPS). The ``source`` of each prediction (``hour``, ``all_hours``, ``none``) is available
from ``RollingBias.explain``.

The "fit" only stores the labelled rows of the last 31 days of the training data as history; the
labels inside the features being predicted are used too (under the rule above), as a live predictor
would, so the baseline keeps rolling through the validation, calibration and test years. The runner
replaces that history with the 31 days just before the predicted split (``set_history``), so the first
day of a split is not predicted from history that is a year or more old. For live use (#13), give the
history explicitly with ``with_history`` (features of the last 31 days with labels).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from forecast_correction.features.builder import (
    HORIZONS,
    LABELS,
    OBS_DELAY_H,
    TARGET_VARS,
    Features,
)
from forecast_correction.models.base import Config, Model

WINDOW_DAYS = 30


class RawMEPS(Model):
    name = "raw"

    def fit(self, train: Features, val: Features | None = None) -> dict[str, Any]:
        return {}

    def predict(self, f: Features) -> np.ndarray:
        return np.zeros((f.table.height, len(LABELS)), np.float32)

    def _save(self, path: Path) -> None:
        pass

    def _load(self, path: Path) -> None:
        pass


class LastError(Model):
    name = "last_error"

    def fit(self, train: Features, val: Features | None = None) -> dict[str, Any]:
        return {}

    def predict(self, f: Features) -> np.ndarray:
        err = f.table["cur_err_t2m"].fill_null(0).to_numpy()
        return np.stack([err if c.startswith("err_t2m") else np.zeros_like(err) for c in LABELS], axis=1).astype(np.float32)

    def _save(self, path: Path) -> None:
        pass

    def _load(self, path: Path) -> None:
        pass


@dataclass
class RollingBiasConfig(Config):
    window_days: int = WINDOW_DAYS


class RollingBias(Model):
    name = "rolling_bias"
    Config = RollingBiasConfig

    def __init__(self, config: Config | None = None, **overrides: Any) -> None:
        super().__init__(config, **overrides)
        self.history = _empty_history()

    def fit(self, train: Features, val: Features | None = None) -> dict[str, Any]:
        self.with_history(train.table)
        return {"history_rows": self.history.height}

    def set_history(self, before: Features) -> None:
        self.with_history(before.table)

    def with_history(self, table: pl.DataFrame) -> RollingBias:
        """Keep the labelled rows of the last ``window_days + 1`` days of ``table`` as history."""
        h = table.select("station_id", "issue_time", *LABELS)
        if h.height:
            h = h.filter(pl.col("issue_time") > h["issue_time"].max() - timedelta(days=self.config.window_days + 1))
        self.history = h.filter(pl.any_horizontal(pl.col(LABELS).is_not_null()))
        return self

    def predict(self, f: Features) -> np.ndarray:
        return self.explain(f.table)[0]

    def explain(self, table: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Predictions ``(n, 8)`` and, per entry, which estimate was used: 2 = same hour of day,
        1 = all hours (fallback), 0 = none (zero)."""
        query = table.select("station_id", "issue_time")
        known = table.select("station_id", "issue_time", *LABELS) if set(LABELS) <= set(table.columns) else None
        hist = pl.concat([self.history, known]) if known is not None else self.history
        # rows of the predicted features win over history rows for the same sample
        hist = hist.unique(["station_id", "issue_time"], keep="last", maintain_order=True)
        return _rolling_bias(query, hist, self.config.window_days)

    def _save(self, path: Path) -> None:
        self.history.write_parquet(path / "history.parquet")

    def _load(self, path: Path) -> None:
        self.history = pl.read_parquet(path / "history.parquet")


def _empty_history() -> pl.DataFrame:
    schema = {"station_id": pl.Int64, "issue_time": pl.Datetime("us", "UTC")} | dict.fromkeys(LABELS, pl.Float32)
    return pl.DataFrame(schema=schema)


def _rolling_bias(query: pl.DataFrame, hist: pl.DataFrame, window_days: int) -> tuple[np.ndarray, np.ndarray]:
    """Dense implementation: per station an hourly array of each label, prefix sums along the hour
    axis (all-hours fallback) and along every 24th hour (same hour of day)."""
    n = query.height
    pred = np.zeros((n, len(LABELS)), np.float32)
    source = np.zeros((n, len(LABELS)), np.int8)
    if n == 0:
        return pred, source
    times = pl.concat([query["issue_time"], hist["issue_time"]])
    t0 = times.min()
    stations = pl.concat([query["station_id"], hist["station_id"]]).unique().sort()
    s_index = {s: i for i, s in enumerate(stations.to_list())}
    n_hours = int((times.max() - t0) / timedelta(hours=1)) + 1
    n_hours += -n_hours % 24  # whole days, so the hour axis reshapes to (days, 24)

    def idx(df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        hours = ((df["issue_time"] - t0).dt.total_minutes() // 60).to_numpy()
        return df["station_id"].replace_strict(s_index, return_dtype=pl.Int64).to_numpy(), hours

    qs, qh = idx(query)
    hs, hh = idx(hist)
    window_h = 24 * window_days
    for j, (v, h) in enumerate((v, h) for v in TARGET_VARS for h in HORIZONS):
        values = np.zeros((len(stations), n_hours))
        counts = np.zeros((len(stations), n_hours))
        lab = hist[f"err_{v}_{h}h"].to_numpy()
        ok = ~np.isnan(lab.astype(float))
        values[hs[ok], hh[ok]] = lab[ok]
        counts[hs[ok], hh[ok]] = 1

        # same hour of day: issue hours t - 24k, k_min <= k <= window_days
        k_min = -(-(h + OBS_DELAY_H) // 24)  # ceil((h + delay) / 24)
        s_hour = _strided_window(values, qs, qh, 24, k_min, window_days)
        c_hour = _strided_window(counts, qs, qh, 24, k_min, window_days)
        # fallback: all hours in [t - window_h, t - h - delay]
        s_all = _strided_window(values, qs, qh, 1, h + OBS_DELAY_H, window_h)
        c_all = _strided_window(counts, qs, qh, 1, h + OBS_DELAY_H, window_h)
        use_hour = c_hour > 0
        use_all = ~use_hour & (c_all > 0)
        pred[use_hour, j] = s_hour[use_hour] / c_hour[use_hour]
        pred[use_all, j] = s_all[use_all] / c_all[use_all]
        source[use_hour, j] = 2
        source[use_all, j] = 1
    return pred, source


def _strided_window(a: np.ndarray, rows: np.ndarray, hours: np.ndarray, stride: int, k_min: int, k_max: int) -> np.ndarray:
    """For each (row, hour) query: sum of ``a[row, hour - stride*k]`` for k = k_min … k_max
    (indices before 0 count as 0), via a prefix sum along every ``stride``-th hour."""
    n_rows, n_hours = a.shape
    # prefix[:, i] = a[:, i] + a[:, i - stride] + ...
    prefix = a.reshape(n_rows, n_hours // stride, stride).cumsum(axis=1).reshape(n_rows, n_hours)

    def at(i: np.ndarray) -> np.ndarray:
        out = np.zeros(len(i))
        valid = i >= 0
        out[valid] = prefix[rows[valid], i[valid]]
        return out

    return at(hours - stride * k_min) - at(hours - stride * (k_max + 1))
