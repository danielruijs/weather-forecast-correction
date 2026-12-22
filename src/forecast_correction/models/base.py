"""What every model implements, the model registry, and runtime/memory measurement.

A model predicts the 8 ``LABELS`` (observed − forecast) from a ``Features`` object::

    model = make_model("xgboost", learning_rate=0.05)
    info = model.fit(train, val)          # val: chronological validation for tuning / early stopping
    model.save(path); model = load_model(path)
    pred = model.predict(features)        # (n, 8) float32, LABELS order

Config values are dataclass fields of each model's ``Config``, so the CLI can set them with
``--param name=value`` and every run records them.
"""

from __future__ import annotations

import importlib
import json
import os
import platform
import resource
import sys
import time
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, ClassVar, Self

import numpy as np

from forecast_correction.features.builder import Features

# name -> "module:Class"; imported lazily so e.g. XGBoost runs don't import torch
REGISTRY = {
    "raw": "forecast_correction.models.baselines:RawMEPS",
    "last_error": "forecast_correction.models.baselines:LastError",
    "rolling_bias": "forecast_correction.models.baselines:RollingBias",
    "xgboost": "forecast_correction.models.xgb:XGBoostModel",
    "tabpfn": "forecast_correction.models.tabpfn_station:TabPFNStation",
    "lstm": "forecast_correction.models.sequence:LSTMModel",
    "transformer": "forecast_correction.models.sequence:TransformerModel",
    "wn2_transformer": "forecast_correction.models.wn2_head:WN2TransformerModel",  # #17 extension, not a core candidate
}


@dataclass
class Config:
    """Base for model configs; subclasses add fields with defaults."""

    seed: int = 0


class Model(ABC):
    name: ClassVar[str]
    Config: ClassVar[type[Config]] = Config

    def __init__(self, config: Config | None = None, **overrides: Any) -> None:
        cfg = config or self.Config()
        unknown = set(overrides) - {f.name for f in fields(cfg)}
        if unknown:
            raise TypeError(f"{self.name}: unknown config fields {sorted(unknown)}; known: {[f.name for f in fields(cfg)]}")
        self.config = type(cfg)(**{**asdict(cfg), **overrides})

    @abstractmethod
    def fit(self, train: Features, val: Features | None = None) -> dict[str, Any]:
        """Train on ``train``; ``val`` may be used for tuning and early stopping. Returns facts worth
        recording (chosen parameters, best iteration, ...)."""

    @abstractmethod
    def predict(self, f: Features) -> np.ndarray:
        """``(n, 8)`` predicted errors in ``LABELS`` order; works without labels (live mode)."""

    @classmethod
    def refit_config(cls, fit_info: dict[str, Any]) -> dict[str, Any]:
        """Config overrides that refit the model on train + validation (no validation left) with
        what ``fit`` chose on validation, e.g. the number of trees or epochs. Default: none."""
        return {}

    def set_history(self, before: Features) -> None:
        """Give the model the rows just before the ones it will predict (labels included). Models
        that need recent outcomes (the rolling bias) use them; the others ignore them."""

    @abstractmethod
    def _save(self, path: Path) -> None: ...

    @abstractmethod
    def _load(self, path: Path) -> None: ...

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        meta = {"model": self.name, "config": asdict(self.config)}
        (path / "model.json").write_text(json.dumps(meta, indent=2, default=str))
        self._save(path)

    @classmethod
    def load(cls, path: Path) -> Self:
        meta = json.loads((path / "model.json").read_text())
        model = cls(cls.Config(**meta["config"]))
        model._load(path)
        return model


def model_class(name: str) -> type[Model]:
    if name not in REGISTRY:
        raise KeyError(f"unknown model {name!r}; known: {sorted(REGISTRY)}")
    module, cls = REGISTRY[name].split(":")
    return getattr(importlib.import_module(module), cls)


def make_model(name: str, **config: Any) -> Model:
    return model_class(name)(**config)


def load_model(path: Path) -> Model:
    name = json.loads((path / "model.json").read_text())["model"]
    return model_class(name).load(path)


# --- measurement ------------------------------------------------------------------------------


def peak_rss_mb() -> float:
    """Peak resident memory of this process so far (ru_maxrss is KiB on Linux, bytes on macOS)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024


def _torch():
    return sys.modules.get("torch")  # only if the model already imported it


def gpu_peak_mb() -> float | None:
    torch = _torch()
    if torch is not None and torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 2**20
    if torch is not None and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.mps.driver_allocated_memory() / 2**20  # current, not peak: MPS has no peak counter
    return None


@contextmanager
def measure():
    """Wall time, peak process RSS and (for torch on CUDA) peak GPU memory of a block::

    with measure() as m: model.fit(...)
    m["seconds"], m["peak_rss_mb"], m["gpu_peak_mb"]
    """
    torch = _torch()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    out: dict[str, float | None] = {}
    t0 = time.perf_counter()
    try:
        yield out
    finally:
        out["seconds"] = round(time.perf_counter() - t0, 3)
        out["peak_rss_mb"] = round(peak_rss_mb(), 1)
        gpu = gpu_peak_mb()
        out["gpu_peak_mb"] = round(gpu, 1) if gpu is not None else None


def machine() -> dict[str, Any]:
    info: dict[str, Any] = {"platform": platform.platform(), "python": platform.python_version(), "cpus": os.cpu_count()}
    torch = _torch()
    if torch is not None:
        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name()
    return info


def pick_device(requested: str = "auto") -> str:
    """``auto`` → cuda, then mps, then cpu."""
    if requested != "auto":
        return requested
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
