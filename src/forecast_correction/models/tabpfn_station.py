"""TabPFN-3.5-Fast per station (#8).

TabPFN does not train weights: a "fit" loads a *context* (labelled rows) and predicts the query rows
in one forward pass. Each station and output gets its own chronological context: that station's
training-split rows with a known label. Validation, calibration and test rows are never in a context
during model comparison, because ``fit`` only receives the training split. A context larger than
``max_context`` keeps the most recent rows (the plan expects ~70k rows = every hour of the station's
training years, below TabPFN's limits, so normally nothing is dropped).

``save`` writes the context rows themselves (``contexts.parquet``, the feature columns plus labels)
and a reference per context (station, label, issue-time range, row count), so predictions can be
reproduced without the feature files.

``benchmark`` measures one representative context: weight load time, fit (context load) time,
prediction time and peak GPU memory, with the context and query row counts, and extrapolates to all
stations x outputs, to check the plan's ~20 s per fit assumption.

The weights are gated on Hugging Face: ``fc-train tabpfn-download`` accepts the TabPFN-3.5 license
once (TabPFN opens a browser, or reads ``TABPFN_TOKEN``) and stores them in ``data/pretrained/tabpfn/``
(``TABPFN_MODEL_CACHE_DIR`` overrides).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from forecast_correction.config import DATA_DIR
from forecast_correction.features.builder import LABELS, Features
from forecast_correction.models.base import (
    Config,
    Model,
    gpu_peak_mb,
    peak_rss_mb,
    pick_device,
)
from forecast_correction.models.tabular import feature_columns, matrix

# keep the built model in memory between fits instead of reloading the checkpoint per context
os.environ.setdefault("TABPFN_MODEL_CACHE_SIZE", "1")
# weights live next to the data (data/pretrained/tabpfn/), so a local download is reused and can be uploaded to Modal
os.environ.setdefault("TABPFN_MODEL_CACHE_DIR", str(DATA_DIR / "pretrained" / "tabpfn"))

N_STATIONS = 142  # plan §4, for the full-run estimate


@dataclass
class TabPFNConfig(Config):
    version: str = "v3.5-fast"
    max_context: int = 70_000
    n_estimators: int = 8
    device: str = "auto"
    ignore_pretraining_limits: bool = True  # also allows > 1000 rows on CPU (slow; for local pilots)
    memory_saving_mode: bool | str = "auto"  # True batches TabPFN's computations (needed on small CPU machines)
    query_batch: int = 2048  # predict at most this many rows per forward pass, bounding peak memory


class TabPFNStation(Model):
    name = "tabpfn"
    Config = TabPFNConfig

    def __init__(self, config: Config | None = None, **overrides: Any) -> None:
        super().__init__(config, **overrides)
        self.columns: list[str] = []
        self.contexts = pl.DataFrame()  # station_id, issue_time, feature columns, labels
        self.timings: list[dict[str, Any]] = []
        self._regressor = None

    # --- context -----------------------------------------------------------------------------

    def fit(self, train: Features, val: Features | None = None) -> dict[str, Any]:
        self.columns = feature_columns(train.table)
        t = train.table.select("station_id", "issue_time", *self.columns, *LABELS)
        self.contexts = t.filter(pl.any_horizontal(pl.col(LABELS).is_not_null()))
        return {"contexts": self.references(), "n_features": len(self.columns)}

    def context(self, station_id: int, label: str) -> pl.DataFrame:
        """The station's most recent ``max_context`` rows with a known ``label``, oldest first."""
        c = self.contexts.filter((pl.col("station_id") == station_id) & pl.col(label).is_not_null())
        return c.sort("issue_time").tail(self.config.max_context)

    def references(self) -> list[dict[str, Any]]:
        refs = []
        for (sid,), g in self.contexts.group_by(["station_id"], maintain_order=True):
            for label in LABELS:
                c = g.filter(pl.col(label).is_not_null()).sort("issue_time").tail(self.config.max_context)
                refs.append(
                    {
                        "station_id": sid,
                        "label": label,
                        "rows": c.height,
                        "first_issue_time": c["issue_time"].min().isoformat() if c.height else None,
                        "last_issue_time": c["issue_time"].max().isoformat() if c.height else None,
                    }
                )
        return refs

    # --- prediction --------------------------------------------------------------------------

    def regressor(self):
        if self._regressor is None:
            from tabpfn import TabPFNRegressor
            from tabpfn.constants import ModelVersion

            c = self.config
            self._regressor = TabPFNRegressor.create_default_for_version(
                ModelVersion(c.version),
                n_estimators=c.n_estimators,
                device=pick_device(c.device),
                ignore_pretraining_limits=c.ignore_pretraining_limits,
                memory_saving_mode=c.memory_saving_mode,
                random_state=c.seed,
            )
        return self._regressor

    def predict_one(self, station_id: int, label: str, query: pl.DataFrame) -> tuple[np.ndarray, dict[str, Any]]:
        """Load one context and predict ``query`` rows; returns predictions and timings."""
        ctx = self.context(station_id, label)
        info: dict[str, Any] = {"station_id": station_id, "label": label, "context_rows": ctx.height, "query_rows": query.height}
        if ctx.height == 0:
            return np.full(query.height, np.nan, np.float32), info | {"skipped": "no context"}
        reg = self.regressor()
        t0 = time.perf_counter()
        reg.fit(matrix(ctx, self.columns), ctx[label].to_numpy().astype(np.float32))
        t1 = time.perf_counter()
        X = matrix(query, self.columns)
        b = self.config.query_batch
        parts = [reg.predict(X[i : i + b]) for i in range(0, len(X), b)]
        pred = np.concatenate(parts).astype(np.float32) if parts else np.zeros(0, np.float32)
        t2 = time.perf_counter()
        return pred, info | {"fit_s": round(t1 - t0, 3), "predict_s": round(t2 - t1, 3)}

    def predict(self, f: Features) -> np.ndarray:
        """Stations without a context (not in the training split) get NaN."""
        out = np.full((f.table.height, len(LABELS)), np.nan, np.float32)
        rows = f.table.with_row_index("_row")
        for (sid,), q in rows.group_by(["station_id"], maintain_order=True):
            idx = q["_row"].to_numpy()
            for j, label in enumerate(LABELS):
                pred, info = self.predict_one(sid, label, q)
                out[idx, j] = pred
                self.timings.append(info)
        return out

    # --- benchmark ---------------------------------------------------------------------------

    def benchmark(self, station_id: int, label: str, query: pl.DataFrame, repeats: int = 2) -> dict[str, Any]:
        """Time one representative context. ``construct_s`` and the first call include loading and
        building the model; the last call is the steady-state cost per context."""
        t0 = time.perf_counter()
        self.regressor()
        construct_s = time.perf_counter() - t0
        runs = [self.predict_one(station_id, label, query)[1] for _ in range(repeats)]
        steady = runs[-1]
        per_fit = steady["fit_s"] + steady["predict_s"]
        return {
            "version": self.config.version,
            "device": pick_device(self.config.device),
            "n_estimators": self.config.n_estimators,
            "n_features": len(self.columns),
            "context_rows": steady["context_rows"],
            "query_rows": steady["query_rows"],
            "construct_s": round(construct_s, 3),
            "first_call_s": round(runs[0]["fit_s"] + runs[0]["predict_s"], 3),  # includes building the model
            "fit_s": steady["fit_s"],
            "predict_s": steady["predict_s"],
            "peak_gpu_mb": gpu_peak_mb(),
            "peak_rss_mb": round(peak_rss_mb(), 1),
            "estimate_full_run_h": round(per_fit * N_STATIONS * len(LABELS) / 3600, 2),
            "estimate_note": (
                f"{N_STATIONS} stations x {len(LABELS)} outputs x (fit + predict) at these row counts; "
                "scale by the planned rows (~70k context, ~17k query) if this context is smaller"
            ),
        }

    # --- persistence -------------------------------------------------------------------------

    def _save(self, path: Path) -> None:
        (path / "columns.json").write_text(json.dumps(self.columns))
        self.contexts.write_parquet(path / "contexts.parquet")
        (path / "contexts.json").write_text(json.dumps(self.references(), indent=1))

    def _load(self, path: Path) -> None:
        self.columns = json.loads((path / "columns.json").read_text())
        self.contexts = pl.read_parquet(path / "contexts.parquet")


def download_weights(version: str = "v3.5-fast") -> str:
    """Fetch the weights through TabPFN's own loader (license prompt on first use) by fitting a
    tiny random context once; returns the cache directory."""
    model = TabPFNStation(version=version, device="cpu", n_estimators=1)
    rng = np.random.default_rng(0)
    model.regressor().fit(rng.random((20, 3)), rng.random(20))
    return os.environ["TABPFN_MODEL_CACHE_DIR"]
