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
from typing import Any

import numpy as np

from forecast_correction.config import DATA_DIR
from forecast_correction.features.builder import Features
from forecast_correction.models.sequence import SequenceConfig, SequenceModel

SNAPSHOT_NS = 6 * 3600 * 10**9
MIN_DELAY_H = 9  # ERA5's 12-hour assimilation windows reach s + 9 h for the 00Z and 12Z analyses
_TABLES: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}  # path → (times ns, station ids, latents f16)


def default_latents_dir() -> Path:
    from forecast_correction.wn2.extract import version_name

    return DATA_DIR / "wn2" / "latents" / version_name()


def load_station_latents(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(times (T,) int64 ns, station_id (S,), latents (T, S, d) float16)`` from the monthly files, cached per path.
    Only the station arrays are read. Raises if files disagree on stations or overlap in time."""
    key = str(Path(path).resolve())
    if key not in _TABLES:
        files = sorted(Path(path).glob("*.npz"))
        if not files:
            raise FileNotFoundError(f"no latent files in {path}")
        times, lats, ids = [], [], None
        for f in files:
            with np.load(f) as z:
                if ids is None:
                    ids = z["station_id"]
                elif not np.array_equal(z["station_id"], ids):
                    raise ValueError(f"{f.name}: stations differ from {files[0].name}")
                times.append(z["times"].astype("datetime64[ns]").astype(np.int64))
                lats.append(z["station_latents"])
        t = np.concatenate(times)
        if np.any(np.diff(t) <= 0):
            raise ValueError(f"{path}: latent times are not strictly increasing")
        _TABLES[key] = (t, ids, np.concatenate(lats))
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


class WN2TransformerModel(SequenceModel):
    name = "wn2_transformer"
    encoder = "transformer"
    Config = WN2Config

    def __init__(self, config=None, **overrides: Any) -> None:
        super().__init__(config, **overrides)
        if self.config.use_latents and self.config.latent_delay_h < MIN_DELAY_H:
            raise ValueError(f"latent_delay_h={self.config.latent_delay_h}: under {MIN_DELAY_H} h the ERA5 latent has assimilated "
                             "observations after the issue time")
        self.latent_mean: list[float] | None = None
        self.latent_std: list[float] | None = None
        self.latent_pca: list[list[float]] | None = None  # (k, d) components, rows scaled by 1 / their std
        self._device_table: tuple[str, Any] | None = None

    # --- the latent table ---------------------------------------------------------------------------

    def _path(self) -> Path:
        return Path(self.config.latents_dir) if self.config.latents_dir else default_latents_dir()

    def _table(self):
        return load_station_latents(self._path())

    def _rows_and_coverage(self, f: Features) -> tuple[np.ndarray, float]:
        times, ids, lat = self._table()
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

    # --- hooks of SequenceModel ---------------------------------------------------------------------

    def _n_extra(self) -> int:
        if not self.config.use_latents:
            return 0
        return (self.config.latent_pcs or self._table()[2].shape[-1]) + 1  # + the present flag

    def _extra_hidden(self) -> int:
        return self.config.latent_hidden

    def _prepare_extra(self, train: Features) -> None:
        if not self.config.use_latents:
            return
        rows, _ = self._rows_and_coverage(train)
        lat = self._table()[2]
        flat = lat.reshape(-1, lat.shape[-1])
        used = np.unique(rows[rows < len(flat)])
        if not len(used):
            raise ValueError("no training row has a latent; check latents_dir and latent_delay_h")
        x = flat[used].astype(np.float64)
        mean, std = x.mean(0), x.std(0)
        std = np.where(std > 1e-6, std, 1.0)
        self.latent_mean, self.latent_std = mean.tolist(), std.tolist()
        self.latent_pca = None
        k = self.config.latent_pcs
        if k:
            z = (x - mean) / std
            _, sv, vt = np.linalg.svd(z, full_matrices=False)
            pc_std = sv[:k] / np.sqrt(max(len(z) - 1, 1))
            self.latent_pca = (vt[:k] / np.where(pc_std > 1e-9, pc_std, 1.0)[:, None]).tolist()
        self._device_table = None

    def _extra_rows(self, f: Features) -> np.ndarray | None:
        return self._rows_and_coverage(f)[0] if self.config.use_latents else None

    def _extra_batch(self, rows: np.ndarray, device):
        import torch

        key = str(device)
        if self._device_table is None or self._device_table[0] != key:
            lat = self._table()[2]
            flat = lat.reshape(-1, lat.shape[-1])
            mean, std = np.asarray(self.latent_mean, np.float32), np.asarray(self.latent_std, np.float32)
            proj = None if self.latent_pca is None else np.asarray(self.latent_pca, np.float32).T  # (d, k)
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

    def _ckpt_extra(self) -> dict[str, Any]:
        return {"latent_mean": self.latent_mean, "latent_std": self.latent_std, "latent_pca": self.latent_pca}

    def _load_extra(self, ckpt: dict[str, Any]) -> None:
        self.latent_mean, self.latent_std = ckpt.get("latent_mean"), ckpt.get("latent_std")
        self.latent_pca = ckpt.get("latent_pca")
        self._device_table = None

    def fit(self, train: Features, val: Features | None = None) -> dict[str, Any]:
        info = super().fit(train, val)
        if self.config.use_latents:
            times, ids, lat = self._table()
            info["latents"] = {
                "dir": str(self._path()), "times": int(len(times)), "stations": int(len(ids)), "dim": int(lat.shape[-1]),
                "first": str(np.datetime64(int(times[0]), "ns")), "last": str(np.datetime64(int(times[-1]), "ns")),
                "delay_h": self.config.latent_delay_h, "pcs": self.config.latent_pcs,
                "train_coverage": self._rows_and_coverage(train)[1],
                "val_coverage": self._rows_and_coverage(val)[1] if val is not None and val.table.height else None,
            }
        return info

    def predict(self, f: Features) -> np.ndarray:
        if self.config.use_latents and f.table.height:
            _, coverage = self._rows_and_coverage(f)
            if coverage < 1.0:
                import logging

                logging.getLogger(__name__).warning("%.1f %% of rows have no WN2 latent (zeros used)", 100 * (1 - coverage))
        return super().predict(f)
