"""XGBoost (#7): one regressor per output (variable x horizon) on the common station-hour features.

Tuning is chronological: every candidate in ``grid`` is fitted on the training split with early
stopping on the validation split, and the candidate with the lowest validation RMSE is kept, per
output. The chosen parameters and best iteration are returned by ``fit`` (and so recorded in
``run.json``). Rows whose label is null are left out per output, not per row.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from forecast_correction.features.builder import LABELS, Features
from forecast_correction.models.base import Config, Model
from forecast_correction.models.tabular import feature_columns, matrix

log = logging.getLogger(__name__)

DEFAULT_GRID: list[dict[str, Any]] = [
    {"max_depth": 6, "learning_rate": 0.05, "min_child_weight": 1},
    {"max_depth": 8, "learning_rate": 0.05, "min_child_weight": 10},
    {"max_depth": 4, "learning_rate": 0.1, "min_child_weight": 1},
]


@dataclass
class XGBoostConfig(Config):
    n_estimators: int = 2000  # upper bound; early stopping on validation picks the number
    early_stopping_rounds: int = 50
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    tree_method: str = "hist"
    device: str = "auto"  # auto → "cuda" when a GPU is available, else "cpu"
    n_jobs: int = -1
    include_station_id: bool = False
    grid: list[dict[str, Any]] = field(default_factory=lambda: [dict(g) for g in DEFAULT_GRID])
    fixed: dict[str, Any] | None = None  # refit: per label, the params and best_iteration chosen on validation


class XGBoostModel(Model):
    name = "xgboost"
    Config = XGBoostConfig

    def __init__(self, config: Config | None = None, **overrides: Any) -> None:
        super().__init__(config, **overrides)
        self.columns: list[str] = []
        self.boosters: dict[str, Any] = {}
        self._resolved_device: str | None = None

    @classmethod
    def refit_config(cls, fit_info: dict[str, Any]) -> dict[str, Any]:
        return {"fixed": fit_info["chosen"]}

    def _device(self) -> str:
        """Training device, resolved once per model (``auto`` asks torch whether CUDA is available)."""
        if self._resolved_device is None:
            if self.config.device != "auto":
                self._resolved_device = self.config.device
            else:
                import torch

                self._resolved_device = "cuda" if torch.cuda.is_available() else "cpu"  # XGBoost has no MPS backend
        return self._resolved_device

    def _regressor(self, params: dict[str, Any], early_stopping: bool, n_estimators: int | None = None):
        from xgboost import XGBRegressor

        c = self.config
        return XGBRegressor(
            n_estimators=n_estimators or c.n_estimators,
            subsample=c.subsample,
            colsample_bytree=c.colsample_bytree,
            tree_method=c.tree_method,
            device=self._device(),
            n_jobs=c.n_jobs,
            random_state=c.seed,
            early_stopping_rounds=c.early_stopping_rounds if early_stopping else None,
            eval_metric="rmse",
            **params,
        )

    def fit(self, train: Features, val: Features | None = None) -> dict[str, Any]:
        self.columns = feature_columns(train.table, self.config.include_station_id)
        X = matrix(train.table, self.columns)
        Xv = matrix(val.table, self.columns) if val is not None and val.table.height else None
        chosen: dict[str, Any] = {}
        for label in LABELS:
            y = train.table[label].to_numpy().astype(np.float32)
            ok = ~np.isnan(y)
            if not ok.any():
                # e.g. +24 h on a pilot shorter than a day: predict 0 (= raw MEPS) and say so
                log.warning("no training labels for %s; it predicts 0", label)
                self.boosters[label] = None
                chosen[label] = {"params": None, "best_iteration": None, "val_rmse": None, "fallback": "no labels, predicts 0"}
                continue
            yv = val.table[label].to_numpy().astype(np.float32) if Xv is not None else None
            okv = ~np.isnan(yv) if yv is not None else None
            if Xv is None or not okv.any():
                # refit: the params and tree count chosen on validation (same count on more data);
                # otherwise (smoke runs) the first grid entry with all trees
                fixed = (self.config.fixed or {}).get(label) or {}
                params = fixed.get("params") or self.config.grid[0]
                it = fixed.get("best_iteration")
                n_trees = it + 1 if it is not None else None
                reg = self._regressor(params, early_stopping=False, n_estimators=n_trees).fit(X[ok], y[ok], verbose=False)
                self.boosters[label] = reg
                chosen[label] = {"params": params, "best_iteration": it, "val_rmse": None}
                continue
            best = None
            for params in self.config.grid:
                reg = self._regressor(params, early_stopping=True)
                reg.fit(X[ok], y[ok], eval_set=[(Xv[okv], yv[okv])], verbose=False)
                rmse = float(reg.best_score)
                if best is None or rmse < best[0]:
                    best = (rmse, params, reg)
            rmse, params, reg = best
            self.boosters[label] = reg
            chosen[label] = {"params": params, "best_iteration": int(reg.best_iteration), "val_rmse": rmse}
        for reg in self.boosters.values():
            if reg is not None:
                # predict takes CPU numpy arrays, as a reloaded model does; a CUDA booster would fall back
                # with a device-mismatch warning on every call
                reg.set_params(device="cpu")
        return {"n_features": len(self.columns), "device": self._device(), "chosen": chosen}

    def predict(self, f: Features) -> np.ndarray:
        X = matrix(f.table, self.columns)
        out = np.empty((len(X), len(LABELS)), np.float32)
        for j, label in enumerate(LABELS):
            reg = self.boosters[label]
            # an early-stopped model predicts with its best iteration by default
            out[:, j] = reg.predict(X) if reg is not None else 0.0
        return out

    def _save(self, path: Path) -> None:
        (path / "columns.json").write_text(json.dumps(self.columns))
        for label, reg in self.boosters.items():
            if reg is not None:
                reg.get_booster().save_model(path / f"{label}.ubj")  # keeps best_iteration for predict

    def _load(self, path: Path) -> None:
        from xgboost import XGBRegressor

        self.columns = json.loads((path / "columns.json").read_text())
        for label in LABELS:
            file = path / f"{label}.ubj"
            if file.exists():
                reg = XGBRegressor()
                reg.load_model(file)
            else:
                reg = None
            self.boosters[label] = reg

