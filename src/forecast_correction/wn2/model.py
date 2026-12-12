"""Frozen WeatherNext Cyclones Mini (WN2-Mini, 1°) with its mesh latents exposed (#17). Needs the JAX
image of ``modal_wn2.py`` (``weathernext`` v0.3.0, haiku, xarray_jax).

The network is grid → icosahedral mesh (10,242 nodes, GNN encoder) → 16-layer mesh transformer
(width 512) → mesh → grid (GNN decoder). The representation we keep is the mesh state after the
transformer: 512 numbers per node, the input of the decoder. ``Mini.run`` returns it together with
the normal one-step (+6 h) forecast from the same forward pass, so the forecast can check that the
inputs were built correctly.

Only the first two predictor wrappers are kept (input normalisation and the SST NaN cleaner): one
step needs no autoregressive ``hk.scan`` and no ensemble wrapper, and capturing an intermediate
array out of a scan would fail. FGN conditions on a 32-number noise vector per forward pass; a fixed
``seed`` makes the latents a deterministic function of the input (the same "ensemble member" every time).
"""

import contextlib
import dataclasses
import io
import os
import time
import urllib.request
from pathlib import Path

import haiku as hk
import jax
import numpy as np
import xarray as xr
from weathernext.utils import checkpoint, data_modalities, data_utils, fiddle_config_io
from weathernext.weathernext2 import architecture, fgn

from forecast_correction.wn2 import DEFAULT_SPLIT

CONFIG_NAME = "weathernext2/configs/WeatherNextCyclones_Mini"
WEIGHTS_URL = "https://storage.googleapis.com/dm_graphcast/weathernext2/params/WeatherNextCyclones_Mini_%3C{split}.npz"


@contextlib.contextmanager
def _capture_mesh_latents(box: dict):
    """While tracing, record the mesh state that the decoder receives (keyword call in ForwardPass)."""
    original = architecture.ForwardPass._decode_lat_lon_grid_data_from_mesh

    def decode(self, **kwargs):
        mesh = kwargs["latent_mesh_data"]
        box["latents"] = getattr(mesh.data, "main", mesh.data)
        return original(self, **kwargs)

    architecture.ForwardPass._decode_lat_lon_grid_data_from_mesh = decode
    try:
        yield
    finally:
        architecture.ForwardPass._decode_lat_lon_grid_data_from_mesh = original


@dataclasses.dataclass
class Output:
    forecast: xr.Dataset  # +6 h, WN2 target variables
    latents: np.ndarray  # (n_nodes, 512) float32, mesh state after the processor
    seconds: float


class Mini:
    def __init__(self, split: str = DEFAULT_SPLIT, cache_dir: Path | None = None, seed: int = 0):
        start = time.perf_counter()
        self.split = split
        self.config = fiddle_config_io.get_fiddle_config_by_name(CONFIG_NAME)
        self.weights_bytes, self.params = self._load_params(split, cache_dir)
        self.load_seconds = time.perf_counter() - start

        kwargs = self.config.predictor_kwargs["noisy_function_kwargs"]
        # splash attention is a TPU (Pallas) kernel; on GPU and CPU use the demo's block-diagonal attention
        self.attention = "splash_mha" if jax.default_backend() == "tpu" else "triblockdiag_mha"
        kwargs["mesh_model_ctor"].keywords["transformer_kwargs"]["attention_type"] = self.attention
        self.mesh_splits = kwargs["mesh_num_splits"]
        self.task = self.config.task
        self.predictor_config = cfg = fgn.PredictorConfig(
            task=self.task,
            predictor_constructor=self.config.predictor_constructor,
            predictor_kwargs=self.config.predictor_kwargs,
            predictor_wrappers=self.config.predictor_wrappers[:2],  # normalisation, NaN cleaner
        )

        @hk.transform
        def forward(inputs, targets_template, forcings):
            box = {}
            with _capture_mesh_latents(box):
                preds = fgn.construct_predictor(cfg)(inputs, targets_template=targets_template, forcings=forcings)
            return preds, box["latents"]

        self._forward = jax.jit(forward.apply)
        self._rng = jax.random.PRNGKey(seed)
        self.node_lat, self.node_lon = self._mesh_nodes()

    @staticmethod
    def _load_params(split: str, cache_dir: Path | None):
        path = cache_dir / f"WeatherNextCyclones_Mini_{split}.npz" if cache_dir else None
        if path and path.exists():
            blob = path.read_bytes()
        else:
            with urllib.request.urlopen(WEIGHTS_URL.format(split=split)) as r:
                blob = r.read()
            if path:  # atomically: up to 20 containers share this cache, and a half-written file would stick
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
                tmp.write_bytes(blob)
                os.replace(tmp, path)
        return len(blob), checkpoint.load(io.BytesIO(blob), fgn.CheckPoint).params

    def _mesh_nodes(self) -> tuple[np.ndarray, np.ndarray]:
        """Node latitudes/longitudes in the model's (permuted) node order, before padding."""
        mesh = data_modalities.TriangularMeshData.with_icosahedral_mesh(data=None, splits_list=[2] * self.mesh_splits)
        return np.asarray(mesh.lat, np.float64).reshape(-1), np.asarray(mesh.lon, np.float64).reshape(-1)

    @property
    def target_only_variables(self) -> tuple[str, ...]:
        return tuple(v for v in self.task.target_variables if v not in self.task.input_variables)

    def split_batch(self, snapshot: xr.Dataset):
        """A 3-time snapshot (t − 6 h, t, t + 6 h) → (inputs, targets, forcings) for one step."""
        return data_utils.extract_inputs_targets_forcings(
            snapshot, target_lead_times=slice("6h", "6h"), **dataclasses.asdict(self.task))

    def run(self, inputs: xr.Dataset, targets: xr.Dataset, forcings: xr.Dataset, rng: jax.Array | None = None) -> Output:
        """One forward pass. ``rng`` overrides the fixed seed (the FGN noise draw)."""
        start = time.perf_counter()
        preds, latents = self._forward(self.params, self._rng if rng is None else rng, inputs, targets * np.nan, forcings)
        latents = np.asarray(jax.block_until_ready(latents), dtype=np.float32)
        forecast = jax.device_get(preds)
        seconds = time.perf_counter() - start
        n = len(self.node_lat)
        latents = np.squeeze(latents)  # drop the batch axis of size 1
        if latents.ndim != 2:
            raise ValueError(f"unexpected mesh latent shape {latents.shape}")
        if latents.shape[0] < n:  # (features, nodes) → (nodes, features)
            latents = latents.T
        return Output(forecast=forecast, latents=latents[:n], seconds=seconds)


def gpu_peak_bytes() -> int | None:
    stats = jax.devices()[0].memory_stats() or {}
    return stats.get("peak_bytes_in_use")
