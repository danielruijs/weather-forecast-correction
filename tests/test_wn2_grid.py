"""Grid helpers of the WN2 extension (#17): the 0.25° → 1° regrid and station → mesh-node lookup."""

import numpy as np
import pytest

from forecast_correction.wn2 import grid

ERA5_LAT = np.linspace(90, -90, 721)  # ERA5 on Google Cloud: descending latitude
ERA5_LON = np.arange(0, 360, 0.25)


@pytest.fixture(scope="module")
def weights():
    return grid.conservative_weights(ERA5_LAT, ERA5_LON)


def test_weights_are_normalised_and_local(weights):
    w_lat, w_lon = weights
    assert w_lat.shape == (181, 721) and w_lon.shape == (360, 1440)
    np.testing.assert_allclose(w_lat.sum(1), 1, rtol=1e-12)
    np.testing.assert_allclose(w_lon.sum(1), 1, rtol=1e-12)
    # 1° cell at 60°N uses the five 0.25° rows 60.5 … 59.5, the outer two at half width
    row = w_lat[np.where(grid.DST_LAT == 60)[0][0]]
    used = ERA5_LAT[row > 0]
    assert sorted(used.tolist()) == [59.5, 59.75, 60.0, 60.25, 60.5]
    # 0° longitude wraps around: 359.5, 359.75, 0, 0.25, 0.5
    assert sorted(ERA5_LON[w_lon[0] > 0].tolist()) == [0.0, 0.25, 0.5, 359.5, 359.75]


def test_regrid_keeps_constants_and_orients_south_to_north(weights):
    lat2d = np.broadcast_to(ERA5_LAT[:, None], (721, 1440))
    out = grid.regrid(np.stack([np.full((721, 1440), 7.0), lat2d]), *weights)
    assert out.shape == (2, 181, 360)
    np.testing.assert_allclose(out[0], 7.0, rtol=1e-6)
    # a field equal to latitude comes out ascending and close to the cell's latitude; the area weighting
    # pulls each cell's mean slightly towards the equator (by < 0.1°, most near the poles)
    lat_out = out[1, 1:-1, 0]
    assert np.all(np.diff(lat_out) > 0)
    np.testing.assert_allclose(lat_out, grid.DST_LAT[1:-1], atol=0.1)
    assert np.all(np.abs(lat_out) <= np.abs(grid.DST_LAT[1:-1]) + 1e-4)


def test_regrid_conserves_the_global_mean(weights):
    rng = np.random.default_rng(0)
    f = rng.normal(size=(721, 1440))
    src_area = np.diff(np.sin(np.deg2rad(np.clip(np.r_[90.125, ERA5_LAT[:-1] - 0.125, -90], -90, 90))))  # descending
    out = grid.regrid(f, *weights)
    dst_area = np.diff(np.sin(np.deg2rad(np.clip(np.r_[-90, grid.DST_LAT[:-1] + 0.5, 90], -90, 90))))
    src_mean = (np.abs(src_area)[:, None] * f).sum() / (np.abs(src_area).sum() * 1440)
    dst_mean = (dst_area[:, None] * out).sum() / (dst_area.sum() * 360)
    assert dst_mean == pytest.approx(src_mean, abs=1e-6)


def test_regrid_leaves_out_nan_and_masks_mostly_missing_cells(weights):
    f = np.full((721, 1440), 280.0)
    f[:, 4:] = np.nan  # only 0°, 0.25°, 0.5°, 0.75° E valid (land elsewhere)
    out = grid.regrid(f, *weights)
    # cell 0° spans -0.5 … 0.5: its 0.25° sources 359.5 (half), 359.75, 0, 0.25, 0.5 (half); valid 2.5 of 4 widths
    assert out[90, 0] == pytest.approx(280.0)
    # cell 1° spans 0.5 … 1.5: valid 0.5 (half) and 0.75 → 1.5 of 4 widths: kept by default (as WeatherBench2),
    # NaN when at least half must be valid
    assert out[90, 1] == pytest.approx(280.0)
    assert np.isnan(grid.regrid(f, *weights, min_valid=0.5)[90, 1])
    assert np.isnan(out[90, 2]) and np.isnan(out[90, 359])  # nothing valid


def test_nearest_nodes_and_inverse_distance_weights():
    node_lat, node_lon = np.array([60.0, 61.0, 50.0, 60.0]), np.array([15.0, 15.0, 15.0, 17.0])
    idx, w, dist = grid.nearest_nodes(node_lat, node_lon, [60.0, 60.4], [15.0, 15.0], k=2)
    assert idx[0, 0] == 0 and w[0].tolist() == [1.0, 0.0]  # on a node
    assert idx[1].tolist() == [0, 1]
    assert dist[1, 0] == pytest.approx(0.4 * np.pi / 180 * grid.EARTH_RADIUS_KM, rel=1e-6)
    np.testing.assert_allclose(w.sum(1), 1)
    assert w[1, 0] == pytest.approx(0.6)  # 1/0.4 : 1/0.6 → 0.6 : 0.4
    values = np.arange(8, dtype=float).reshape(4, 2)
    np.testing.assert_allclose(grid.combine(values, idx, w)[1], 0.6 * values[0] + 0.4 * values[1])


def test_nearest_nodes_handles_longitude_wrap():
    idx, _, dist = grid.nearest_nodes([0.0, 0.0], [359.5, 180.0], [0.0], [-0.4], k=1)
    assert idx[0, 0] == 0 and dist[0, 0] < 15


def test_weighted_rmse_ignores_nan_and_weights_by_area():
    lat = np.array([0.0, 60.0])
    a, b = np.zeros((2, 3)), np.array([[1.0, 1, 1], [3, 3, np.nan]])
    # weights cos 0 = 1 (×3) and cos 60 = 0.5 (×2): (3·1 + 2·0.5·9) / (3 + 1)
    assert grid.weighted_rmse(a, b, lat) == pytest.approx(np.sqrt(12 / 4))
