"""LSTM (#9) and Transformer (#10) on station sequences. Both share everything except the encoder.

Inputs per sample (plan §7, "head" design):

- **sequence** ``f.seq`` (24 hours x 18 channels, oldest first): normalised per channel with
  training means/stds, missing values set to 0, plus a 0/1 "present" channel for each of the 15
  observation and MEPS channels → 33 channels;
- **head** the table columns that are not already in the sequence (``obs_*_lag*`` are): MEPS at the
  four target hours, run age and leads, current error, station position/elevations, time of day and
  year. Normalised, missing → 0, plus a present flag for every column that has gaps in training.

The encoder turns the sequence into one vector (LSTM: last hidden state; Transformer: a learned
summary token over 24 positions with learned position embeddings). It is concatenated with an MLP
embedding of the head inputs and a final MLP predicts the 8 errors in ``LABELS`` order.

Targets are standardised per output, and the loss is the mean squared error over the *known* labels
only (a null label contributes nothing). Training uses the validation split for early stopping and
keeps the best epoch. The checkpoint (``model.pt``) holds the weights, the normalisation statistics
and the column order, so it can be reloaded and predict on its own.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from forecast_correction.features.builder import (
    LABELS,
    SEQ_CHANNELS,
    Features,
    tabular_feature_columns,
)
from forecast_correction.models.base import Config, Model, load_model, pick_device
from forecast_correction.models.tabular import matrix

log = logging.getLogger(__name__)

# channels that can be missing get a "present" flag; meps_lead and the hour encodings carry no gaps of their own
MASKED_CHANNELS = tuple(i for i, c in enumerate(SEQ_CHANNELS) if c.startswith(("obs_", "meps_")) and c != "meps_lead")


def head_columns(table: pl.DataFrame) -> list[str]:
    """Table features not already in the sequence."""
    return [c for c in tabular_feature_columns(table) if not c.startswith("obs_")]


@dataclass
class SequenceConfig(Config):
    d_model: int = 64
    layers: int = 2
    heads: int = 4  # transformer only
    dropout: float = 0.1
    head_hidden: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 512
    max_epochs: int = 50
    patience: int = 5
    device: str = "auto"
    num_threads: int = 0  # torch CPU threads; 0 = torch default
    # refit without validation: the learning rate of each epoch as early stopping's run used it (the
    # plateau schedule then has nothing to react to); the last value is kept for later epochs
    lr_schedule: list[float] | None = None
    # yearly update (plan §6): start from this saved model's weights and normalisation instead of fresh ones.
    # The normalisation, head_flagged included, stays the first checkpoint's: a head column without gaps in
    # that year gets no present flag later, and its later gaps are filled with that year's mean.
    init_from: str | None = None


@dataclass
class Normaliser:
    """Means/stds computed on training data only; NaN-aware."""

    seq_mean: list[float]
    seq_std: list[float]
    head_mean: list[float]
    head_std: list[float]
    head_flagged: list[int]  # head columns with gaps in training → get a present flag
    y_mean: list[float]
    y_std: list[float]

    @classmethod
    def fit(cls, seq: np.ndarray, head: np.ndarray, y: np.ndarray) -> Normaliser:
        def stats(a: np.ndarray) -> tuple[list[float], list[float]]:
            with np.errstate(all="ignore"):
                m = np.nanmean(a, axis=0)
                s = np.nanstd(a, axis=0)
            m = np.where(np.isfinite(m), m, 0.0)
            s = np.where(np.isfinite(s) & (s > 1e-6), s, 1.0)
            return m.astype(float).tolist(), s.astype(float).tolist()

        sm, ss = stats(seq.reshape(-1, seq.shape[-1]))
        hm, hs = stats(head)
        ym, ys = stats(y)
        flagged = np.flatnonzero(np.isnan(head).any(axis=0)).tolist()
        return cls(sm, ss, hm, hs, flagged, ym, ys)


def _encode(seq: np.ndarray, head: np.ndarray, norm: Normaliser) -> tuple[np.ndarray, np.ndarray]:
    s = (seq - np.asarray(norm.seq_mean, np.float32)) / np.asarray(norm.seq_std, np.float32)
    present = ~np.isnan(seq[:, :, MASKED_CHANNELS])
    s = np.concatenate([np.nan_to_num(s, nan=0.0), present.astype(np.float32)], axis=-1)
    h = (head - np.asarray(norm.head_mean, np.float32)) / np.asarray(norm.head_std, np.float32)
    flags = ~np.isnan(head[:, norm.head_flagged])
    h = np.concatenate([np.nan_to_num(h, nan=0.0), flags.astype(np.float32)], axis=-1)
    return s.astype(np.float32), h.astype(np.float32)


def _build_net(encoder: str, n_seq: int, n_head: int, cfg: SequenceConfig, n_extra: int = 0, extra_hidden: int = 64):
    """The encoder + head net. ``n_extra`` > 0 adds a third branch for an extra per-sample vector (the WN2
    latents, ``wn2_head.py``); with 0 the modules, their order and so their initialisation are unchanged."""
    import torch
    from torch import nn

    class LSTMEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lstm = nn.LSTM(n_seq, cfg.d_model, cfg.layers, batch_first=True, dropout=cfg.dropout if cfg.layers > 1 else 0.0)

        def forward(self, x):
            _, (h, _) = self.lstm(x)
            return h[-1]

    class TransformerEncoder(nn.Module):
        def __init__(self, length: int = 24) -> None:
            super().__init__()
            self.inp = nn.Linear(n_seq, cfg.d_model)
            self.pos = nn.Parameter(torch.zeros(1, length + 1, cfg.d_model))
            self.summary = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
            nn.init.normal_(self.pos, std=0.02)
            nn.init.normal_(self.summary, std=0.02)
            layer = nn.TransformerEncoderLayer(
                cfg.d_model, cfg.heads, 4 * cfg.d_model, cfg.dropout, batch_first=True, norm_first=True
            )
            self.encoder = nn.TransformerEncoder(layer, cfg.layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(cfg.d_model)

        def forward(self, x):
            z = torch.cat([self.summary.expand(len(x), -1, -1), self.inp(x)], dim=1) + self.pos
            return self.norm(self.encoder(z)[:, 0])

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = LSTMEncoder() if encoder == "lstm" else TransformerEncoder()
            self.head_in = nn.Sequential(nn.Linear(n_head, cfg.head_hidden), nn.GELU())
            self.out = nn.Sequential(
                nn.Linear(cfg.d_model + cfg.head_hidden + (extra_hidden if n_extra else 0), cfg.head_hidden),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.head_hidden, len(LABELS)),
            )
            if n_extra:  # created last, so the modules above initialise exactly as without it
                self.extra_in = nn.Sequential(
                    nn.Linear(n_extra, 2 * extra_hidden), nn.GELU(), nn.Dropout(cfg.dropout),
                    nn.Linear(2 * extra_hidden, extra_hidden), nn.GELU(),
                )

        def forward(self, seq, head, extra=None):
            parts = [self.encoder(seq), self.head_in(head)]
            if extra is not None:
                parts.append(self.extra_in(extra))
            return self.out(torch.cat(parts, dim=-1))

    return Net()


class SequenceModel(Model):
    """Shared training loop; subclasses only name the encoder."""

    encoder: str
    Config = SequenceConfig

    def __init__(self, config: Config | None = None, **overrides: Any) -> None:
        super().__init__(config, **overrides)
        self.head_cols: list[str] = []
        self.norm: Normaliser | None = None
        self.net = None
        self.history: list[dict[str, float]] = []
        self.extra = None  # see "an optional extra per-sample input"

    def _inputs(self, f: Features) -> tuple[np.ndarray, np.ndarray]:
        return _encode(f.seq, matrix(f.table, self.head_cols), self.norm)

    # --- an optional extra per-sample input ---------------------------------------------------------
    # ``self.extra`` (None here; the WN2 head sets one) is an object with ``width`` (inputs per sample), ``hidden``
    # (its branch's size), ``prepare(train)``, ``rows(f)`` (one index per row), ``batch(rows, device)`` (a float
    # tensor) and ``state()`` / ``load_state(ckpt)`` (what the checkpoint keeps). Without it nothing changes.

    def _net(self, n_seq: int, n_head: int):
        e = self.extra
        return _build_net(self.encoder, n_seq, n_head, self.config, e.width if e else 0, e.hidden if e else 64)

    def _targets(self, f: Features) -> np.ndarray:
        y = f.table.select(pl.col(LABELS).cast(pl.Float32)).to_numpy()
        return ((y - np.asarray(self.norm.y_mean, np.float32)) / np.asarray(self.norm.y_std, np.float32)).astype(np.float32)

    @classmethod
    def refit_config(cls, fit_info: dict[str, Any]) -> dict[str, Any]:
        """As many epochs as early stopping chose, replaying the learning rates of those epochs: the
        plateau schedule has no validation to react to in the refit. Runs recorded before ``lr`` was
        in the history refit at the constant initial rate."""
        best = fit_info["best_epoch"]
        lrs = [row["lr"] for row in fit_info.get("history", [])[: best + 1] if "lr" in row]
        return {"max_epochs": best + 1, "lr_schedule": lrs if len(lrs) == best + 1 else None}

    def fit(self, train: Features, val: Features | None = None) -> dict[str, Any]:
        import torch

        cfg = self.config
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        if cfg.num_threads:
            torch.set_num_threads(cfg.num_threads)
        device = torch.device(pick_device(cfg.device))

        self.head_cols = head_columns(train.table)
        head = matrix(train.table, self.head_cols)
        if cfg.init_from:
            # warm start keeps the previous normalisation: the weights were learnt on those input scales
            prev = load_model(Path(cfg.init_from))
            if type(prev) is not type(self) or prev.head_cols != self.head_cols:
                raise ValueError(f"{cfg.init_from} is not a {self.name} with the same input columns")
            # the saved run records this config, so a different network size would only fail when reloaded
            changed = [k for k in ("d_model", "layers", "heads", "head_hidden") if getattr(prev.config, k) != getattr(cfg, k)]
            if changed:
                raise ValueError(f"{cfg.init_from} was trained with other {', '.join(changed)} than this config")
            self.norm, net = prev.norm, prev.net
        else:
            y_raw = train.table.select(pl.col(LABELS).cast(pl.Float32)).to_numpy()
            self.norm = Normaliser.fit(train.seq, head, y_raw)

        X_seq, X_head = _encode(train.seq, head, self.norm)
        if not cfg.init_from:
            net = self._net(X_seq.shape[-1], X_head.shape[-1])

        Y = self._targets(train)
        if self.extra is not None:
            self.extra.prepare(train)
        extra_rows = self.extra.rows(train) if self.extra is not None else None
        has_val = val is not None and val.table.height > 0 and not np.isnan(self._targets(val)).all()
        if has_val:
            V_seq, V_head = self._inputs(val)
            VY = self._targets(val)
            val_extra_rows = self.extra.rows(val) if self.extra is not None else None

        self.net = net.to(device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=max(1, cfg.patience // 2))
        rng = np.random.default_rng(cfg.seed)

        best = (math.inf, -1, None)
        self.history = []
        t_start = time.perf_counter()
        replay = cfg.lr_schedule if cfg.lr_schedule and not has_val else None
        if cfg.lr_schedule and has_val:
            log.warning("lr_schedule is ignored: with a validation split the plateau schedule sets the learning rate")
        for epoch in range(cfg.max_epochs):
            if replay:
                for group in opt.param_groups:
                    group["lr"] = replay[min(epoch, len(replay) - 1)]
            lr = opt.param_groups[0]["lr"]  # the rate this epoch trains with
            self.net.train()
            order = rng.permutation(len(Y))
            total, count = 0.0, 0
            for i in range(0, len(order), cfg.batch_size):
                b = order[i : i + cfg.batch_size]
                loss, n = self._loss(X_seq[b], X_head[b], Y[b], device, None if extra_rows is None else extra_rows[b])
                if n == 0:
                    continue
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                total += loss.item() * n
                count += n
            row = {"epoch": epoch, "lr": lr, "train_loss": total / max(count, 1)}
            if has_val:
                row["val_loss"] = self._evaluate(V_seq, V_head, VY, device, val_extra_rows)
                sched.step(row["val_loss"])
                if row["val_loss"] < best[0]:
                    best = (row["val_loss"], epoch, {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()})
                elif epoch - best[1] >= cfg.patience:
                    self.history.append(row)
                    break
            self.history.append(row)
        if best[2] is not None:
            self.net.load_state_dict(best[2])
        self.net.to("cpu")
        n_params = sum(p.numel() for p in self.net.parameters())
        return {
            "device": str(device),
            "epochs_run": len(self.history),
            "best_epoch": best[1] if has_val else len(self.history) - 1,
            "best_val_loss": best[0] if has_val else None,
            "n_params": n_params,
            "n_seq_channels": X_seq.shape[-1],
            "n_head_inputs": X_head.shape[-1],
            "n_extra_inputs": self.extra.width if self.extra is not None else 0,
            "train_seconds": round(time.perf_counter() - t_start, 2),
            "history": self.history,
        }

    def _loss(self, seq: np.ndarray, head: np.ndarray, y: np.ndarray, device, extra: np.ndarray | None = None):
        import torch

        target = torch.from_numpy(y).to(device)
        known = ~torch.isnan(target)
        n = int(known.sum())
        extra_input = None if extra is None else self.extra.batch(extra, device)
        pred = self.net(torch.from_numpy(seq).to(device), torch.from_numpy(head).to(device), extra_input)
        diff = torch.where(known, pred - torch.nan_to_num(target), torch.zeros_like(pred))
        return (diff**2).sum() / max(n, 1), n

    def _evaluate(self, seq: np.ndarray, head: np.ndarray, y: np.ndarray, device, extra: np.ndarray | None = None) -> float:
        import torch

        self.net.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(y), 4 * self.config.batch_size):
                s = slice(i, i + 4 * self.config.batch_size)
                loss, n = self._loss(seq[s], head[s], y[s], device, None if extra is None else extra[s])
                total += loss.item() * n
                count += n
        return total / max(count, 1)

    def predict(self, f: Features) -> np.ndarray:
        import torch

        seq, head = self._inputs(f)
        extra = self.extra.rows(f) if self.extra is not None else None
        device = torch.device(pick_device(self.config.device))
        self.net.to(device).eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(seq), 4 * self.config.batch_size):
                s = slice(i, i + 4 * self.config.batch_size)
                extra_input = None if extra is None else self.extra.batch(extra[s], device)
                out.append(self.net(torch.from_numpy(seq[s]).to(device), torch.from_numpy(head[s]).to(device), extra_input).cpu().numpy())
        self.net.to("cpu")
        z = np.concatenate(out) if out else np.zeros((0, len(LABELS)), np.float32)
        return (z * np.asarray(self.norm.y_std, np.float32) + np.asarray(self.norm.y_mean, np.float32)).astype(np.float32)

    def _save(self, path: Path) -> None:
        import torch

        torch.save(
            {
                "state_dict": self.net.state_dict(),
                "norm": asdict(self.norm),
                "head_cols": self.head_cols,
                "seq_channels": list(SEQ_CHANNELS),
                "labels": list(LABELS),
                "history": self.history,
                **(self.extra.state() if self.extra is not None else {}),
            },
            path / "model.pt",
        )

    def _load(self, path: Path) -> None:
        import torch

        ckpt = torch.load(path / "model.pt", map_location="cpu", weights_only=True)
        if ckpt["seq_channels"] != list(SEQ_CHANNELS) or ckpt["labels"] != list(LABELS):
            raise ValueError("checkpoint was trained with a different sequence channel or label order")
        self.norm = Normaliser(**ckpt["norm"])
        self.head_cols = ckpt["head_cols"]
        self.history = ckpt["history"]
        if self.extra is not None:
            self.extra.load_state(ckpt)
        n_seq = len(SEQ_CHANNELS) + len(MASKED_CHANNELS)
        n_head = len(self.head_cols) + len(self.norm.head_flagged)
        self.net = self._net(n_seq, n_head)
        self.net.load_state_dict(ckpt["state_dict"])


class LSTMModel(SequenceModel):
    name = "lstm"
    encoder = "lstm"


class TransformerModel(SequenceModel):
    name = "transformer"
    encoder = "transformer"
