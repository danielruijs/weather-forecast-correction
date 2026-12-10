"""Local zarr stores shaped like the real public ones, built from DeepMind's 1° sample input (HRES,
2024-10-06 18Z, 10-07 00Z and 06Z), so the WN2 code can be tested offline against known values.

| fake | like | layout quirks reproduced |
|---|---|---|
| ``arco`` | ARCO-ERA5 | 0.5° (the 0.25° geometry costs 4× the disk; ``arco_quarter`` has it for one field), latitude 90 → -90, ``latitude``/``longitude`` names, extra pressure levels holding poison values, static fields with a time axis |
| ``wb2`` | WeatherBench2 1° ERA5 | dims ``(time, level, longitude, latitude)``, ascending latitude, static fields without time; values are the sample's exactly |
| ``hres`` | WeatherBench2 HRES analysis | like ``arco`` but latitude -90 → 90, no SST and no static fields; temperatures + ``HRES_OFFSET`` (K), the rest equal |
| ``wb2_descending`` | a 1° store stored north to south | as ``wb2`` with latitude 90 → -90 |

``arco`` also holds 06 12Z (a copy of 18Z, for the "6 h earlier" snapshot) and the SST of the three sample
times 6 days earlier (sample SST + ``SST_LAG_MARK``), as the HRES fallback reads it; everything else at those
times is NaN.
"""

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import xarray as xr

from forecast_correction.wn2 import era5

CACHE = Path(os.environ.get("WN2_CACHE", Path(__file__).resolve().parents[2] / "data" / "wn2" / "cache"))
# three Swedish stations: Stockholm, Abisko, Lund
STATIONS = [{"station_id": 98230, "lat": 59.3417, "lon": 18.0549}, {"station_id": 188790, "lat": 68.3538, "lon": 18.8164},
            {"station_id": 53430, "lat": 55.7137, "lon": 13.2124}]

T0 = datetime(2024, 10, 6, 18, tzinfo=UTC)
SAMPLE_TIMES = [T0, T0 + timedelta(hours=6), T0 + timedelta(hours=12)]
ISSUE = SAMPLE_TIMES[1]
EARLIER = T0 - timedelta(hours=6)
SST_LAG = timedelta(days=6)
POISON = 1e9  # far above any real value (geopotential at 50 hPa is ~2e5)
HRES_OFFSET = 0.25  # K, on the temperatures only: a realistic analysis difference
HRES_SHIFTED = ("temperature", "2m_temperature")
SST_LAG_MARK = 1.0
EXTRA_LEVELS = (1, 975)  # in ARCO's 37, not in the 13


def naive(t: datetime) -> np.datetime64:
    return np.datetime64(t.replace(tzinfo=None), "ns")


def sample_value(sample: xr.Dataset, var: str, i: int | None) -> np.ndarray:
    """(level,) lat, lon at sample time index i, ascending latitude (the sample's own orientation)."""
    da = sample[var]
    if "batch" in da.dims:
        da = da.isel(batch=0, time=i)
    order = [d for d in ("level", "lat", "lon") if d in da.dims]
    return da.transpose(*order).values.astype(np.float32)


def _bilinear(a: np.ndarray, lat_q: np.ndarray, lon_q: np.ndarray) -> np.ndarray:
    p = lat_q + 90
    i0 = np.clip(np.floor(p).astype(int), 0, 179)
    fl = (p - i0)[:, None]
    a = a[..., i0, :] * (1 - fl) + a[..., i0 + 1, :] * fl
    j0 = np.floor(lon_q).astype(int) % 360
    fq = lon_q - np.floor(lon_q)
    return a[..., j0] * (1 - fq) + a[..., (j0 + 1) % 360] * fq


def upsample(a: np.ndarray, res: float) -> np.ndarray:
    """1° (…, 181 ascending, 360) → ``res``° (…, descending, periodic lon), bilinear. NaN (SST over land)
    keeps the 1° land mask: a fine cell is NaN where its nearest 1° cell is, else the bilinear mean of the
    valid neighbours."""
    lat_q, lon_q = np.linspace(90, -90, int(round(180 / res)) + 1), np.arange(0, 360, res)
    valid = np.isfinite(a)
    if valid.all():
        return _bilinear(a, lat_q, lon_q).astype(np.float32)
    num = _bilinear(np.where(valid, a, 0.0), lat_q, lon_q)
    den = _bilinear(valid.astype(np.float64), lat_q, lon_q)
    near = valid[..., np.clip(np.floor(lat_q + 90.5).astype(int), 0, 180), :][..., np.floor(lon_q + 0.5).astype(int) % 360]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(near & (den > 0), num / den, np.nan).astype(np.float32)


def _levels(sample_levels: np.ndarray) -> np.ndarray:
    return np.array(sorted(set(sample_levels.tolist()) | set(EXTRA_LEVELS)), np.int64)


def _with_poison(values: np.ndarray, sample_levels: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """(13, …) in the sample's level order → (len(levels), …), poison at the extra levels."""
    out = np.full((len(levels), *values.shape[1:]), POISON, np.float32)
    for k, lev in enumerate(sample_levels):
        out[list(levels).index(lev)] = values[k]
    return out


def write_quarter_like(sample: xr.Dataset, path, res: float, times: list[datetime], fill, variables, static: bool,
                       offset: dict[str, float] | None = None, ascending: bool = False) -> None:
    """A 0.25°-style store: ``fill(var, t) -> 1° array or None`` (None → NaN at that time)."""
    n_lat, n_lon = int(round(180 / res)) + 1, int(round(360 / res))
    sample_levels = sample["level"].values
    levels = _levels(sample_levels)
    data = {}
    for var in variables:
        is_level = var in era5.LEVEL_VARS
        shape = (len(levels), n_lat, n_lon) if is_level else (n_lat, n_lon)
        stack = []
        for t in times:
            v = fill(var, t)
            if v is None:
                stack.append(np.full(shape, np.nan, np.float32))
                continue
            up = upsample(v, res) + np.float32((offset or {}).get(var, 0.0))
            stack.append(_with_poison(up, sample_levels, levels) if is_level else up)
        dims = ("time", "level", "latitude", "longitude") if is_level else ("time", "latitude", "longitude")
        data[var] = (dims, np.stack(stack))
    if static:
        for var in era5.STATIC_VARS:
            data[var] = (("time", "latitude", "longitude"),
                         np.stack([upsample(sample_value(sample, var, None), res)] * len(times)))
    ds = xr.Dataset(data, coords={"time": [naive(t) for t in times], "level": levels,
                                  "latitude": np.linspace(90, -90, n_lat).astype(np.float32),
                                  "longitude": np.arange(0, 360, res).astype(np.float32)})
    if ascending:
        ds = ds.isel(latitude=slice(None, None, -1))
    chunks = {v: {"chunks": (1, *ds[v].shape[1:])} for v in ds.data_vars}
    ds.to_zarr(path, mode="w", zarr_format=2, consolidated=True, encoding=chunks)


def _at(sample, var, t):
    if t in SAMPLE_TIMES:
        return sample_value(sample, var, SAMPLE_TIMES.index(t))
    if t == EARLIER:
        return sample_value(sample, var, 0)
    if var == "sea_surface_temperature" and t + SST_LAG in SAMPLE_TIMES:
        return sample_value(sample, var, SAMPLE_TIMES.index(t + SST_LAG)) + np.float32(SST_LAG_MARK)
    return None


def write_arco(sample, path, res: float = 0.5) -> None:
    times = sorted([EARLIER, *SAMPLE_TIMES, *[t - SST_LAG for t in SAMPLE_TIMES]])
    write_quarter_like(sample, path, res, times, lambda v, t: _at(sample, v, t),
                       era5.LEVEL_VARS + era5.SURFACE_VARS, static=True)


def write_arco_quarter(sample, path) -> None:
    """True ARCO geometry (721 × 1440, 0.25°), one surface field at the sample times."""
    write_quarter_like(sample, path, 0.25, SAMPLE_TIMES, lambda v, t: _at(sample, v, t), ("2m_temperature",), static=True)


def write_hres(sample, path, res: float = 0.5) -> None:
    variables = tuple(v for v in era5.LEVEL_VARS + era5.SURFACE_VARS if v != "sea_surface_temperature")
    write_quarter_like(sample, path, res, SAMPLE_TIMES, lambda v, t: _at(sample, v, t), variables, static=False,
                       offset=dict.fromkeys(HRES_SHIFTED, HRES_OFFSET), ascending=True)  # WeatherBench2's HRES runs -90 → 90


def write_wb2(sample, path, lon_shift: float = 0.0, descending: bool = False) -> None:
    """WeatherBench2's 1° layout with the sample's exact values (``lon_shift`` ≠ 0 makes a wrong grid;
    ``descending`` stores latitude 90 → -90, which the reader must flip)."""
    data = {}
    for var in era5.LEVEL_VARS + era5.SURFACE_VARS:
        v = np.stack([sample_value(sample, var, i) for i in range(len(SAMPLE_TIMES))])
        dims = ("time", "level", "latitude", "longitude") if var in era5.LEVEL_VARS else ("time", "latitude", "longitude")
        data[var] = (dims, v)
    for var in era5.STATIC_VARS:
        data[var] = (("latitude", "longitude"), sample_value(sample, var, None))
    ds = xr.Dataset(data, coords={"time": [naive(t) for t in SAMPLE_TIMES], "level": sample["level"].values.astype(np.int64),
                                  "latitude": sample["lat"].values.astype(np.float64),
                                  "longitude": sample["lon"].values.astype(np.float64) + lon_shift})
    if descending:
        ds = ds.isel(latitude=slice(None, None, -1))
    ds = ds.transpose("time", "level", "longitude", "latitude")  # WB2's storage order
    ds.to_zarr(path, mode="w", zarr_format=2, consolidated=True)
