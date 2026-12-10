"""The frozen WN2-Mini and its mesh latents (#17), on CPU with the real Mini_<2023 weights and DeepMind's
sample input. Slow: the first forward pass compiles (minutes on a laptop)."""

from . import fakes
import haiku as hk
import jax
import numpy as np
import pytest
from weathernext.utils.mesh_transformer import MeshSparseTransformer
from weathernext.weathernext2 import architecture, fgn

from forecast_correction.wn2 import era5, feasibility, grid

ORIGINAL_DECODE = architecture.ForwardPass._decode_lat_lon_grid_data_from_mesh
N_NODES = 10 * 4**5 + 2  # icosahedron refined 5 times


@pytest.fixture(scope="module")
def batch(mini, sample):
    return mini.split_batch(sample)


@pytest.fixture(scope="module")
def out(mini, batch):
    return mini.run(*batch)


def test_mesh_nodes(mini):
    assert len(mini.node_lat) == len(mini.node_lon) == N_NODES
    # degrees: the highest nodes sit at ±88.6° (none on the poles), longitudes in [0, 360)
    assert np.abs(mini.node_lat).max() == pytest.approx(88.63, abs=0.01)
    assert mini.node_lat.min() == pytest.approx(-mini.node_lat.max(), abs=1e-4)
    assert 0 <= mini.node_lon.min() and mini.node_lon.max() < 360
    xyz = grid._unit(mini.node_lat, mini.node_lon)
    assert len(np.unique(np.round(xyz, 6), axis=0)) == N_NODES  # no duplicates
    # nearest-neighbour spacing of a 5-times refined icosahedron: ~2° (~220 km)
    _, _, d = grid.nearest_nodes(mini.node_lat, mini.node_lon, mini.node_lat[:200], mini.node_lon[:200], k=2)
    assert 150 < np.median(d[:, 1]) < 300


def test_attention_is_not_the_tpu_kernel_off_tpu(mini):
    assert mini.attention == ("splash_mha" if jax.default_backend() == "tpu" else "triblockdiag_mha")


def test_latents_shape_finite_and_varied(out):
    assert out.latents.shape == (N_NODES, 512) and out.latents.dtype == np.float32
    assert np.isfinite(out.latents).all()
    assert out.latents.std(0).min() > 0  # no dead feature over the globe
    assert np.unique(out.latents[:, :8].round(4), axis=0).shape[0] > 0.99 * N_NODES  # nodes differ


def test_capture_matches_the_transformer_output_and_leaves_the_forecast_unchanged(mini, batch, out):
    """Independent route: unpatched model, the mesh transformer's output intercepted by haiku."""
    def interceptor(next_f, args, kwargs, context):
        res = next_f(*args, **kwargs)
        if isinstance(context.module, MeshSparseTransformer) and context.method_name == "__call__":
            box["mesh"] = getattr(res.data, "main", res.data)
        return res

    @hk.transform
    def reference(inputs, targets, forcings):
        with hk.intercept_methods(interceptor):
            preds = fgn.construct_predictor(mini.predictor_config)(inputs, targets_template=targets, forcings=forcings)
        return preds, box["mesh"]

    box: dict = {}
    inputs, targets, forcings = batch
    preds, mesh = jax.jit(reference.apply)(mini.params, mini._rng, inputs, targets * np.nan, forcings)
    mesh = np.squeeze(np.asarray(mesh, np.float32))[:N_NODES]
    np.testing.assert_allclose(out.latents, mesh, rtol=1e-5, atol=1e-5)
    for v in ("2m_temperature", "geopotential", "sea_surface_temperature"):
        np.testing.assert_allclose(np.asarray(out.forecast[v].values), np.asarray(preds[v].values), rtol=1e-5, atol=1e-4, err_msg=v)
    assert architecture.ForwardPass._decode_lat_lon_grid_data_from_mesh is ORIGINAL_DECODE  # patch undone


def test_deterministic_for_a_seed_and_seed_dependent(mini, batch, out):
    again = mini.run(*batch)
    np.testing.assert_array_equal(again.latents, out.latents)
    other = mini.run(*batch, rng=jax.random.PRNGKey(1))
    diff = feasibility.latent_diff(out.latents, other.latents)
    assert diff["relative_diff_median"] > 0  # FGN's noise reaches the latents …
    assert diff["cosine_median"] > 0.5  # … but does not replace the input's signal


def test_forecast_beats_persistence_on_the_sample(out, sample):
    checks = feasibility._forecast_checks(out.forecast, sample)
    for name, c in checks.items():
        assert c["model"] < c["persistence"], (name, c)
    assert checks["2m_temperature"]["model"] < 2.0  # K, global +6 h


def test_forecast_layout(out, sample, mini):
    f = out.forecast
    assert set(mini.task.target_variables) <= set(f.data_vars)
    assert f["2m_temperature"].shape == (1, 1, 181, 360)
    assert f["temperature"].sizes["level"] == 13
    np.testing.assert_array_equal(f["lat"].values, sample["lat"].values)


def test_pipeline_from_a_regridded_store(mini, out, stores, target_only):
    """Our whole input path (0.5° store → 1°) gives a skilful forecast and latents close to the sample's."""
    snap = era5.Reader(stores["arco"]).snapshot(fakes.SAMPLE_TIMES, target_only)
    res = mini.run(*mini.split_batch(snap))
    for name, c in feasibility._forecast_checks(res.forecast, snap).items():
        assert c["model"] < c["persistence"], (name, c)
    idx, w, _ = grid.nearest_nodes(mini.node_lat, mini.node_lon, [s["lat"] for s in fakes.STATIONS], [s["lon"] for s in fakes.STATIONS], k=3)
    d = feasibility.latent_diff(grid.combine(out.latents, idx, w), grid.combine(res.latents, idx, w))
    assert d["cosine_min"] > 0.9, d
