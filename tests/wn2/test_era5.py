"""ERA5 snapshots in WN2's input layout (#17), against fake stores built from DeepMind's sample input."""

import dataclasses
from datetime import timedelta

from . import fakes
import numpy as np
import pytest
import xarray as xr
from weathernext.utils import data_utils

from forecast_correction.wn2 import era5, grid

INPUTS = era5.LEVEL_VARS + era5.SURFACE_VARS


def rel_err(a, b, lat=grid.DST_LAT) -> float:
    return grid.weighted_rmse(a, b, lat) / float(np.nanstd(b))


@pytest.mark.parametrize("store", ["wb2", "wb2_descending"])
def test_wb2_snapshot_reproduces_the_sample_layout_exactly(stores, sample, target_only, store):
    snap = era5.Reader(stores[store]).snapshot(fakes.SAMPLE_TIMES, target_only)
    for v in INPUTS + era5.STATIC_VARS:
        assert snap[v].dims == sample[v].dims, v
        np.testing.assert_array_equal(snap[v].values, sample[v].values.astype(np.float32), err_msg=v)
    for c in ("lat", "lon", "level", "time", "datetime"):
        np.testing.assert_array_equal(snap[c].values, sample[c].values, err_msg=c)
    assert snap["datetime"].dims == sample["datetime"].dims == ("batch", "time")
    for v in target_only:  # template only
        assert snap[v].dims == ("batch", "time", "lat", "lon") and np.isnan(snap[v].values).all()


def test_model_inputs_equal_the_demo_path(stores, sample, task, target_only):
    """What the model gets from our snapshot equals what DeepMind's demo extracts from its own file."""
    snap = era5.Reader(stores["wb2"]).snapshot(fakes.SAMPLE_TIMES, target_only)
    kw = dict(target_lead_times=slice("6h", "6h"), **dataclasses.asdict(task))
    ours, theirs = data_utils.extract_inputs_targets_forcings(snap, **kw), data_utils.extract_inputs_targets_forcings(sample, **kw)
    for name, a, b in zip(("inputs", "targets", "forcings"), ours, theirs):
        assert set(a.data_vars) == set(b.data_vars), name
        for v in a.data_vars:
            assert a[v].dims == b[v].dims and a[v].shape == b[v].shape, (name, v)
            if name != "targets":  # our targets are a NaN template
                np.testing.assert_allclose(a[v].values, b[v].values, rtol=1e-6, err_msg=f"{name} {v}")
    assert ours[0].sizes["time"] == 2 and ours[1].sizes["time"] == 1


@pytest.fixture(scope="module")
def arco_snap(stores):
    return era5.Reader(stores["arco"]).snapshot(fakes.SAMPLE_TIMES)


@pytest.mark.parametrize("var", INPUTS)
def test_regridded_store_equals_the_reference_regrid_and_is_oriented(arco_snap, sample, var):
    """0.5° store (descending latitude, extra levels, zarr chunks) → 1°: exactly the plain-numpy regrid of the
    same data, at every level. Against the 1° sample itself the round trip smooths (rough fields such as
    vertical velocity lose up to ~45 % of their detail), so there the check is relative: much closer than a
    copy shifted by 1° in longitude or flipped north-south."""
    w = grid.conservative_weights(np.linspace(90, -90, 361), np.arange(0, 360, 0.5))
    truth = fakes.sample_value(sample, var, 1)
    expected = grid.regrid(fakes.upsample(truth, 0.5), *w)
    ours = arco_snap[var].isel(batch=0, time=1).values
    np.testing.assert_allclose(ours, expected, rtol=1e-6, atol=1e-6 * np.nanmax(np.abs(expected)))
    for k in range(truth.shape[0] if truth.ndim == 3 else 1):
        a, b = (ours[k], truth[k]) if truth.ndim == 3 else (ours, truth)
        err = rel_err(a, b)
        assert err < 0.6 * rel_err(np.roll(a, 1, axis=-1), b), k
        assert err < 0.6 * rel_err(a[::-1], b), k


def test_extra_levels_are_never_read(stores):
    snap = era5.Reader(stores["arco"]).snapshot(fakes.SAMPLE_TIMES)
    for v in era5.LEVEL_VARS:
        assert np.nanmax(np.abs(snap[v].values)) < fakes.POISON / 10, v
    np.testing.assert_array_equal(snap["level"].values, era5.LEVELS)


def test_sst_stays_missing_over_land(stores, sample):
    sst = era5.Reader(stores["arco"]).snapshot(fakes.SAMPLE_TIMES)["sea_surface_temperature"].isel(batch=0, time=1).values
    ref = np.isnan(sample["sea_surface_temperature"].isel(batch=0, time=1).values)
    assert not (np.isnan(sst) & ~ref).any()  # every sea cell of the sample has a value (WB2's rule) …
    assert np.isnan(sst).mean() > 0.25  # … and land stays masked
    assert np.nanmin(sst) > 250 and np.nanmax(sst) < 320


def test_quarter_degree_geometry(stores, sample):
    """The real ARCO grid (721 × 1440, 90 → -90) regrids onto the sample's 1° grid in the right place."""
    r = era5.Reader(stores["arco_quarter"])
    assert r.regrid and r.weights[0].shape == (181, 721) and r.weights[1].shape == (360, 1440)
    ours = r.fields([fakes.ISSUE], ("2m_temperature",))["2m_temperature", fakes.ISSUE]
    truth = sample["2m_temperature"].isel(batch=0, time=1).values
    err = rel_err(ours, truth)
    assert err < 0.05 and err < 0.5 * rel_err(np.roll(ours, 1, axis=-1), truth)


def test_hres_borrows_sst_with_lag_and_static_fields(stores, target_only):
    arco = era5.Reader(stores["arco"])
    hres = era5.Reader(stores["hres"])
    with pytest.raises(ValueError, match="fallback"):
        hres.snapshot(fakes.SAMPLE_TIMES, target_only)
    snap = hres.snapshot(fakes.SAMPLE_TIMES, target_only, fallback=arco, fallback_lag=fakes.SST_LAG)
    ref = arco.snapshot(fakes.SAMPLE_TIMES, target_only)
    assert set(hres.borrowed) == {"sea_surface_temperature", *era5.STATIC_VARS}
    # HRES's own variables come from the HRES store, regridded the same way: its temperatures carry the
    # offset (the regrid is linear, so exactly, up to float32 rounding), the rest equal ERA5's here
    for v in INPUTS:
        if v == "sea_surface_temperature":
            continue
        d = snap[v].values.astype(np.float64) - ref[v].values
        expected = fakes.HRES_OFFSET if v in fakes.HRES_SHIFTED else 0.0
        assert abs(np.nanmean(d) - expected) < 1e-4, v
        assert np.nanmax(np.abs(d - expected)) < 1e-6 * np.nanmax(np.abs(ref[v].values)) + 1e-4, v
    # SST from ERA5 six days earlier (marked + 1 K in the fake), static from ERA5 as is
    np.testing.assert_allclose(snap["sea_surface_temperature"].values, ref["sea_surface_temperature"].values + fakes.SST_LAG_MARK,
                               atol=1e-3)
    for v in era5.STATIC_VARS:
        np.testing.assert_array_equal(snap[v].values, ref[v].values)


def test_fields_read_once(stores, monkeypatch):
    calls = []
    real = era5._fetch
    monkeypatch.setattr(era5, "_fetch", lambda ds, v, t: calls.append((v, t)) or real(ds, v, t))
    r = era5.Reader(stores["arco"])
    r.snapshot(fakes.SAMPLE_TIMES)
    first = len(calls)
    assert first == 3 * len(INPUTS) + len(era5.STATIC_VARS)
    r.snapshot([t - timedelta(hours=6) for t in fakes.SAMPLE_TIMES])  # shares two of the three times
    assert len(calls) - first == len(INPUTS) + len(era5.STATIC_VARS)  # one new time; static at the new first time


def test_unknown_1deg_grid_is_rejected(stores):
    with pytest.raises(ValueError, match="unexpected 1° grid"):
        era5.Reader(stores["wb2_shifted"])


def test_missing_time_raises(stores):
    with pytest.raises(KeyError):
        era5.Reader(stores["wb2"]).snapshot([t + timedelta(days=1) for t in fakes.SAMPLE_TIMES])


def test_unpublished_time_raises(stores):
    """ARCO allocates its time axis to 2050: a time not yet published reads as NaN and must not reach the model.
    In the fake, the SST-lag times hold only SST."""
    lagged = [t - fakes.SST_LAG for t in fakes.SAMPLE_TIMES]
    r = era5.Reader(stores["arco"])
    assert np.isfinite(r.fields(lagged, ("sea_surface_temperature",))["sea_surface_temperature", lagged[0]]).any()
    with pytest.raises(ValueError, match="NaN everywhere"):
        r.snapshot(lagged)


def test_snapshot_is_a_plain_dataset(stores, target_only):
    snap = era5.Reader(stores["arco"]).snapshot(fakes.SAMPLE_TIMES, target_only)
    assert isinstance(snap, xr.Dataset)
    assert all(snap[v].dtype == np.float32 for v in snap.data_vars)
    assert snap.sizes == {"batch": 1, "time": 3, "level": 13, "lat": 181, "lon": 360}
