"""Grid helpers for the WeatherNext 2 extension (#17), numpy only, so they run (and are tested) in the
project environment as well as in the JAX image on Modal.

- ``conservative_weights`` / ``regrid``: ERA5's 0.25° grid → WN2-Mini's 1° grid (181 × 360, poles included),
  area-conservative, the way WeatherBench2 builds its 1° ERA5 copy.
- ``nearest_nodes`` / ``combine``: a station's k nearest mesh nodes and their inverse-distance weights.
- ``weighted_rmse``: area-weighted RMSE on a lat/lon grid, for the forecast sanity check.
"""

import numpy as np

EARTH_RADIUS_KM = 6371.0
DST_LAT = np.arange(-90.0, 90.5, 1.0)  # WN2-Mini input grid: ascending latitude, poles included
DST_LON = np.arange(0.0, 360.0, 1.0)


def _edges(centers: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Cell edges of a regular, ascending grid; the outer edges are clipped to [lo, hi]."""
    step = centers[1] - centers[0]
    e = np.concatenate([[centers[0] - step / 2], (centers[:-1] + centers[1:]) / 2, [centers[-1] + step / 2]])
    return np.clip(e, lo, hi)


def _overlap(dst_lo, dst_hi, src_lo, src_hi) -> np.ndarray:
    """(n_dst, n_src) overlap lengths of two sets of intervals."""
    return np.clip(np.minimum(dst_hi[:, None], src_hi[None, :]) - np.maximum(dst_lo[:, None], src_lo[None, :]), 0, None)


def conservative_weights(src_lat, src_lon, dst_lat=DST_LAT, dst_lon=DST_LON) -> tuple[np.ndarray, np.ndarray]:
    """Row-normalised weights ``(w_lat (n_dst_lat, n_src_lat), w_lon (n_dst_lon, n_src_lon))`` such that
    ``w_lat @ field @ w_lon.T`` is the area-weighted mean of the source cells over each destination cell.
    Latitude overlap is measured in sin(lat) (cell area); longitude is periodic. Either grid may be
    ascending or descending (ERA5 on Google Cloud runs 90 → -90)."""
    src_lat, src_lon, dst_lat, dst_lon = (np.asarray(a, dtype=np.float64) for a in (src_lat, src_lon, dst_lat, dst_lon))

    def lat_matrix():
        si, di = np.argsort(src_lat), np.argsort(dst_lat)
        se = np.sin(np.deg2rad(_edges(src_lat[si], -90, 90)))
        de = np.sin(np.deg2rad(_edges(dst_lat[di], -90, 90)))
        w_sorted = _overlap(de[:-1], de[1:], se[:-1], se[1:])
        w = np.empty_like(w_sorted)
        w[np.ix_(di, si)] = w_sorted
        return w

    def lon_matrix():
        si, di = np.argsort(src_lon), np.argsort(dst_lon)
        s, d = src_lon[si], dst_lon[di]
        se, de = _edges(s, -np.inf, np.inf), _edges(d, -np.inf, np.inf)
        w_sorted = sum(_overlap(de[:-1], de[1:], se[:-1] + shift, se[1:] + shift) for shift in (-360.0, 0.0, 360.0))
        w = np.empty_like(w_sorted)
        w[np.ix_(di, si)] = w_sorted
        return w

    w_lat, w_lon = lat_matrix(), lon_matrix()
    return w_lat / w_lat.sum(1, keepdims=True), w_lon / w_lon.sum(1, keepdims=True)


# WeatherBench2's 1° ERA5 (what WN2-Mini was trained on) keeps a cell valid if any of its sources is:
# measured on 2022-12-01 12Z, ``min_valid=0.5`` NaN'd 61 of 272 SST cells around Sweden's coasts that WB2
# has, and moved coastal station latents by up to 22 %
ANY_VALID = 1e-6


def regrid(field: np.ndarray, w_lat: np.ndarray, w_lon: np.ndarray, min_valid: float = ANY_VALID) -> np.ndarray:
    """``field (..., n_src_lat, n_src_lon)`` → ``(..., n_dst_lat, n_dst_lon)`` float32. NaN source cells
    (sea surface temperature over land) are left out of the mean; a destination cell with less than
    ``min_valid`` of its area valid becomes NaN (default: only cells with no valid source, as WeatherBench2)."""
    field = np.asarray(field, dtype=np.float32)
    valid = np.isfinite(field)
    w_lat, w_lon = w_lat.astype(np.float32), w_lon.astype(np.float32)
    num = w_lat @ np.where(valid, field, 0) @ w_lon.T
    if valid.all():
        return num
    frac = w_lat @ valid.astype(np.float32) @ w_lon.T
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / frac
    out[frac < min_valid] = np.nan
    return out


def _unit(lat, lon) -> np.ndarray:
    la, lo = np.deg2rad(np.asarray(lat, dtype=np.float64)), np.deg2rad(np.asarray(lon, dtype=np.float64))
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)


def nearest_nodes(node_lat, node_lon, lat, lon, k: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each point ``(lat[i], lon[i])``: the ``k`` nearest nodes (great-circle), as
    ``(index (n, k), weight (n, k), distance_km (n, k))``, nearest first. Weights are inverse distance
    and sum to 1; a point on a node gets weight 1 for that node."""
    nodes, pts = _unit(node_lat, node_lon), _unit(lat, lon)
    ang = np.arccos(np.clip(pts @ nodes.T, -1.0, 1.0))  # (n, n_nodes) central angles
    idx = np.argsort(ang, axis=1)[:, :k]
    dist = np.take_along_axis(ang, idx, axis=1) * EARTH_RADIUS_KM
    exact = dist < 1e-6
    inv = np.where(exact, 1.0, 1.0 / np.where(exact, 1.0, dist))
    inv = np.where(exact.any(1, keepdims=True), exact.astype(np.float64), inv)
    return idx, inv / inv.sum(1, keepdims=True), dist


def combine(node_values: np.ndarray, idx: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """``node_values (n_nodes, d)`` → per point ``(n, d)``: the weighted mean over its nearest nodes."""
    return np.einsum("nk,nkd->nd", weight, node_values[idx])


def weighted_rmse(a: np.ndarray, b: np.ndarray, lat: np.ndarray) -> float:
    """Area-weighted (cos lat) RMSE over the last two axes (lat, lon), NaNs ignored."""
    w = np.broadcast_to(np.cos(np.deg2rad(np.asarray(lat)))[:, None], np.shape(a)[-2:])
    w = np.broadcast_to(w, np.shape(a))
    sq = (np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) ** 2
    ok = np.isfinite(sq)
    return float(np.sqrt((sq * w)[ok].sum() / w[ok].sum()))
