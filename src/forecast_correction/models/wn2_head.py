"""WeatherNext 2 head (#17 step 3): the Transformer (#10) with the frozen WN2-Mini latents as an extra input.

Everything of the Transformer stays as it is (sequence encoder, head inputs, loss, early stopping, refit); a third
branch embeds the station's 512-number latent (``wn2/extract.py``) and joins the concatenation before the final MLP.
With ``use_latents=false`` the model *is* the Transformer (same modules, same initialisation, same predictions for
the same seed), which makes it the control: the difference between the two is the latents' contribution.

**Which latent a row gets.** Issue time ``t`` uses the newest snapshot ``s`` (00/06/12/18 UTC) with
``s + latent_delay_h ≤ t``: the delay of ECMWF's open HRES analysis live (assumed 9 h; ``wn2/README.md``). It must
also keep ERA5's assimilation window before ``t``: ERA5 analyses in 12-hour 4D-Var windows (09–21 and 21–09 UTC), so
the 00Z and 12Z analyses use observations up to ``s + 9 h`` (06Z and 18Z up to ``s + 3 h``). 9 h is therefore the
smallest leak-free delay, and the model refuses less. At 9 h the latent can reflect the observation at ``t`` itself
(the end of the window), one hour past the features (``t − 1 h``); labels start at ``t + 1 h``. A row without a latent
(outside the extracted span, or a station that has none) gets zeros and a 0 "present" flag.

**Inputs.** Latents are normalised per dimension with means/stds of the training rows' latents, kept in the
checkpoint. With ``latent_pcs`` = k > 0 they are then projected on their k leading principal components (fitted on
the training rows' latents, each scaled to unit variance), so the head sees k numbers instead of 512: the first full
runs overfit, the latents letting the model memorise the training years' weather. The latent table (``(times × stations + 1) × 512`` float16, ~2.1 GB for 2016-2026) is loaded once and
gathered per batch, on the GPU when there is one; per-row copies (≥ 9 GB for the training set) are never made.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from forecast_correction.config import DATA_DIR
from forecast_correction.features.builder import Features
from forecast_correction.models.sequence import SequenceConfig, SequenceModel

SNAPSHOT_NS = 6 * 3600 * 10**9


class LatentTable(NamedTuple):
    times: np.ndarray  # (T,) int64 ns, strictly increasing
    station_id: np.ndarray  # (S,)
    latents: np.ndarray  # (T, S, d) float16

MIN_DELAY_H = 9  # ERA5's 12-hour assimilation windows reach s + 9 h for the 00Z and 12Z analyses
_TABLES: dict[str, LatentTable] = {}  # per resolved path


def default_latents_dir() -> Path:
    from forecast_correction.wn2.extract import version_name

    return DATA_DIR / "wn2" / "latents" / version_name()


def load_station_latents(path: Path) -> LatentTable:
    """The station latents of the monthly files (``wn2.extract.load``, station arrays only), cached per path."""
    from forecast_correction.wn2.extract import load

    key = str(Path(path).resolve())
    if key not in _TABLES:
        z = load(Path(path), keys=("times", "station_id", "station_latents"))
        _TABLES[key] = LatentTable(z["times"].astype("datetime64[ns]").astype(np.int64), z["station_id"], z["station_latents"])
    return _TABLES[key]


def snapshot_for(issue_ns: np.ndarray, delay_h: int) -> np.ndarray:
    """The newest snapshot time (int64 ns) with ``s + delay ≤ t``, for issue times ``t`` (int64 ns, UTC)."""
    s = np.asarray(issue_ns, np.int64) - delay_h * 3600 * 10**9
    return (s // SNAPSHOT_NS) * SNAPSHOT_NS


@dataclass
class WN2Config(SequenceConfig):
    latents_dir: str = ""  # "" → DATA_DIR/wn2/latents/<version> (the Volume's path on Modal)
    latent_delay_h: int = 9
    latent_hidden: int = 64
    use_latents: bool = True
    latent_pcs: int = 0  # 0 = all dimensions; k > 0 = the k leading principal components of the training latents
    # a trained Transformer run's model directory: take its encoder and head-input layer, keep them fixed and train only
    # the new layers (a head on the Transformer's features); "" = train everything from scratch
    base_run: str = ""


class LatentInput:
    """The station's WN2 latent as the Transformer's extra input (``SequenceModel.extra``): which latent each row gets,
    its normalisation (and principal components) fitted on the training rows, and the per-batch gather."""

    def __init__(self, config: WN2Config) -> None:
        self.config = config
        self.mean: list[float] | None = None
        self.std: list[float] | None = None
        self.pca: list[list[float]] | None = None  # (k, d) components, rows scaled by 1 / their std
        self._device_table: tuple[str, Any] | None = None

    @property
    def path(self) -> Path:
        return Path(self.config.latents_dir) if self.config.latents_dir else default_latents_dir()

    @property
    def table(self) -> LatentTable:
        return load_station_latents(self.path)

    @property
    def width(self) -> int:
        return (self.config.latent_pcs or self.table.latents.shape[-1]) + 1  # + the present flag

    @property
    def hidden(self) -> int:
        return self.config.latent_hidden

    def rows_and_coverage(self, f: Features) -> tuple[np.ndarray, float]:
        times, ids, lat = self.table
        n_t, n_s = lat.shape[:2]
        issue = f.table["issue_time"].dt.epoch("ns").to_numpy()
        snap = snapshot_for(issue, self.config.latent_delay_h)
        ti = np.searchsorted(times, snap)
        ok_t = (ti < n_t) & (times[np.minimum(ti, n_t - 1)] == snap)
        pos = {int(s): i for i, s in enumerate(ids)}
        si = np.array([pos.get(int(s), -1) for s in f.table["station_id"].to_numpy()], np.int64)
        ok = ok_t & (si >= 0)
        rows = np.where(ok, ti * n_s + si, n_t * n_s)  # n_t × n_s = the "no latent" row
        return rows.astype(np.int64), float(ok.mean()) if len(ok) else 1.0

    def rows(self, f: Features) -> np.ndarray:
        return self.rows_and_coverage(f)[0]

    def prepare(self, train: Features) -> None:
        rows = self.rows(train)
        lat = self.table.latents
        flat = lat.reshape(-1, lat.shape[-1])
        used = np.unique(rows[rows < len(flat)])
        if not len(used):
            raise ValueError("no training row has a latent; check latents_dir and latent_delay_h")
        x = flat[used].astype(np.float64)
        mean, std = x.mean(0), x.std(0)
        std = np.where(std > 1e-6, std, 1.0)
        self.mean, self.std, self.pca = mean.tolist(), std.tolist(), None
        k = self.config.latent_pcs
        if k:
            z = (x - mean) / std
            _, sv, vt = np.linalg.svd(z, full_matrices=False)
            pc_std = sv[:k] / np.sqrt(max(len(z) - 1, 1))
            self.pca = (vt[:k] / np.where(pc_std > 1e-9, pc_std, 1.0)[:, None]).tolist()
        self._device_table = None

    def batch(self, rows: np.ndarray, device):
        import torch

        key = str(device)
        if self._device_table is None or self._device_table[0] != key:
            lat = self.table.latents
            flat = lat.reshape(-1, lat.shape[-1])
            mean, std = np.asarray(self.mean, np.float32), np.asarray(self.std, np.float32)
            proj = None if self.pca is None else np.asarray(self.pca, np.float32).T  # (d, k)
            width = flat.shape[1] if proj is None else proj.shape[1]
            table = np.zeros((len(flat) + 1, width), np.float16)  # last row: no latent → 0
            for i in range(0, len(flat), 200_000):
                j = min(i + 200_000, len(flat))  # the table has one more row (no latent) than flat
                z = (flat[i:j].astype(np.float32) - mean) / std
                table[i:j] = (z if proj is None else z @ proj).astype(np.float16)
            self._device_table = (key, torch.from_numpy(table).to(device))
        table = self._device_table[1]
        idx = torch.from_numpy(np.ascontiguousarray(rows)).to(device)
        present = (idx < len(table) - 1).float().unsqueeze(1)
        return torch.cat([table[idx].float(), present], dim=1)

    def state(self) -> dict[str, Any]:
        return {"latent_mean": self.mean, "latent_std": self.std, "latent_pca": self.pca}

    def load_state(self, ckpt: dict[str, Any]) -> None:
        self.mean, self.std, self.pca = ckpt.get("latent_mean"), ckpt.get("latent_std"), ckpt.get("latent_pca")
        self._device_table = None

    def describe(self, train: Features, val: Features | None) -> dict[str, Any]:
        times, ids, lat = self.table
        return {"dir": str(self.path), "times": int(len(times)), "stations": int(len(ids)), "dim": int(lat.shape[-1]),
                "first": str(np.datetime64(int(times[0]), "ns")), "last": str(np.datetime64(int(times[-1]), "ns")),
                "delay_h": self.config.latent_delay_h, "pcs": self.config.latent_pcs,
                "train_coverage": self.rows_and_coverage(train)[1],
                "val_coverage": self.rows_and_coverage(val)[1] if val is not None and val.table.height else None}


FROZEN = ("encoder", "head_in")  # with base_run: the modules taken from the base Transformer and kept fixed


def freeze_base(net, base: Path, norm, head_cols: list[str]) -> dict[str, int]:
    """Copy the sequence encoder and the head-input layer from a trained Transformer run (``base`` = its ``model``
    directory) into ``net``, fix them (no gradient) and keep them in eval mode (no dropout), so only the new layers
    train: a head on the frozen Transformer's features. The base must have normalised its inputs identically (the
    same training rows), or its features would mean something else here."""
    import json

    import torch

    meta = json.loads((base / "model.json").read_text())
    if meta["model"] not in ("transformer", "wn2_transformer"):
        raise ValueError(f"{base}: base_run must be a Transformer run, not {meta['model']}")
    ckpt = torch.load(base / "model.pt", map_location="cpu", weights_only=True)
    if ckpt["head_cols"] != head_cols or ckpt["norm"]["seq_mean"] != norm.seq_mean or ckpt["norm"]["head_mean"] != norm.head_mean:
        raise ValueError(f"{base}: the base run normalised its inputs differently (other training rows?)")
    own = net.state_dict()
    copied = {k: v for k, v in ckpt["state_dict"].items() if k.split(".")[0] in FROZEN}
    for k, v in copied.items():
        if k not in own or own[k].shape != v.shape:
            raise ValueError(f"{base}: {k} does not fit this net (another d_model, layers, heads or head_hidden?)")
    net.load_state_dict(copied, strict=False)
    frozen = 0
    for name in FROZEN:
        module = getattr(net, name)
        for p in module.parameters():
            p.requires_grad_(False)
            frozen += p.numel()
        module.train = lambda mode=True, m=module: torch.nn.Module.train(m, False)  # stays in eval mode (no dropout)
        module.eval()
    return {"frozen_params": frozen, "trainable_params": sum(p.numel() for p in net.parameters() if p.requires_grad)}


class WN2TransformerModel(SequenceModel):
    name = "wn2_transformer"
    encoder = "transformer"
    Config = WN2Config

    def __init__(self, config=None, **overrides: Any) -> None:
        super().__init__(config, **overrides)
        if self.config.use_latents and self.config.latent_delay_h < MIN_DELAY_H:
            raise ValueError(f"latent_delay_h={self.config.latent_delay_h}: under {MIN_DELAY_H} h the ERA5 latent has assimilated "
                             "observations after the issue time")
        self.extra = LatentInput(self.config) if self.config.use_latents else None
        self._fitting = False
        self.frozen: dict[str, int] | None = None

    def _net(self, n_seq: int, n_head: int):
        net = super()._net(n_seq, n_head)
        if self.config.base_run and self._fitting:  # when loading, the checkpoint already holds every weight
            self.frozen = freeze_base(net, Path(self.config.base_run), self.norm, self.head_cols)
        return net

    def fit(self, train: Features, val: Features | None = None) -> dict[str, Any]:
        self._fitting = True
        try:
            info = super().fit(train, val)
        finally:
            self._fitting = False
        if self.extra is not None:
            info["latents"] = self.extra.describe(train, val)
        if self.frozen is not None:
            info["base_run"] = {"path": self.config.base_run, **self.frozen}
        return info

    def predict(self, f: Features) -> np.ndarray:
        if self.extra is not None and f.table.height:
            _, coverage = self.extra.rows_and_coverage(f)
            if coverage < 1.0:
                import logging

                logging.getLogger(__name__).warning("%.1f %% of rows have no WN2 latent (zeros used)", 100 * (1 - coverage))
        return super().predict(f)
