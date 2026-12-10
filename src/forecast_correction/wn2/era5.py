"""ERA5 snapshots in WN2-Mini's input layout (#17). Needs xarray, zarr and gcsfs (the ``modal_wn2`` image).

Public stores on Google Cloud, read anonymously:

- ``ARCO``: 0.25°, hourly, 37 levels, 1940 → about a week ago (final ERA5 lags ~3 months; the last
  months are ERA5T). One chunk holds all 37 levels of one variable at one hour (~85 MB compressed), so
  a 13-level snapshot costs the same as a 37-level one: ~0.5 GB per time.
- ``WB2_1DEG``: WeatherBench2's conservative 1° copy (6-hourly, 181 × 360), small, but it ends 2023-01-10.
- ``HRES_T0``: the operational HRES analysis 2016 → 2023-01-10 (WeatherBench2), the live input's counterpart.

ARCO's time axis is allocated to 2050; times not yet published read as NaN, so a field that is NaN
everywhere raises instead of reaching the model.

``snapshot`` returns the WN2 layout: dims ``(batch, time, [level,] lat, lon)``, latitude ascending
-90 … 90, longitude 0 … 359, ``time`` as lead offsets and a ``datetime`` coordinate, static fields
without batch/time; the same layout as the demo data in the ``dm_graphcast`` bucket.
"""

import time as _time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import numpy as np
import xarray as xr

from forecast_correction.wn2 import ARCO, HRES_T0, WB2_1DEG, grid  # noqa: F401  (store URLs re-exported)

LEVEL_VARS = ("temperature", "geopotential", "u_component_of_wind", "v_component_of_wind", "vertical_velocity",
              "specific_humidity")
SURFACE_VARS = ("2m_temperature", "mean_sea_level_pressure", "10m_u_component_of_wind", "10m_v_component_of_wind",
                "sea_surface_temperature")
STATIC_VARS = ("geopotential_at_surface", "land_sea_mask")
LEVELS = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000)  # the 13 WeatherBench levels


def open_store(url: str) -> xr.Dataset:
    """A zarr store (public ``gs://`` read anonymously, or a local path in tests), lat/lon renamed."""
    options = {"storage_options": {"token": "anon"}} if str(url).startswith("gs://") else {}
    ds = xr.open_zarr(url, chunks=None, consolidated=True, **options)
    return ds.rename({k: v for k, v in {"latitude": "lat", "longitude": "lon"}.items() if k in ds.dims})


def _fetch(ds: xr.Dataset, var: str, t: np.datetime64) -> np.ndarray:
    da = ds[var]
    if "time" in da.dims:
        da = da.sel(time=t)
    if "level" in da.dims:
        da = da.sel(level=list(LEVELS))
    return np.asarray(da.transpose(*[d for d in ("level", "lat", "lon") if d in da.dims]).values)


class Reader:
    """Reads snapshots from one store; ``regrid=True`` for the 0.25° store (to 1°), False for WB2's 1°."""

    def __init__(self, url: str, threads: int = 16):
        self.url = url
        self.ds = open_store(url)
        lat, lon = self.ds["lat"].values, self.ds["lon"].values
        self.regrid = len(lat) != len(grid.DST_LAT)
        if self.regrid:
            self.weights = grid.conservative_weights(lat, lon)
        else:
            self.order = np.argsort(lat)  # → ascending
            if not np.allclose(lat[self.order], grid.DST_LAT) or not np.allclose(lon, grid.DST_LON):
                raise ValueError(f"{url}: unexpected 1° grid")
        self.pool = ThreadPoolExecutor(threads)
        self.seconds = {"fetch": 0.0, "regrid": 0.0}
        self._cache: dict[tuple[str, datetime], np.ndarray] = {}

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)

    def forget(self, before: datetime) -> None:
        """Drop cached fields older than ``before`` (a long sequential run would otherwise keep them all)."""
        self._cache = {k: a for k, a in self._cache.items() if k[1] >= before}

    def _to_1deg(self, a: np.ndarray) -> np.ndarray:
        return grid.regrid(a, *self.weights) if self.regrid else a[..., self.order, :].astype(np.float32)

    def fields(self, times: list[datetime], variables: tuple[str, ...]) -> dict[tuple[str, datetime], np.ndarray]:
        """``{(var, time): array on the 1° grid}``, fetched in parallel (one task per variable and time);
        fields already read are reused."""
        keys = [(v, t) for t in times for v in variables]
        todo = [k for k in keys if k not in self._cache]
        start = _time.perf_counter()
        raw = list(self.pool.map(lambda k: _fetch(self.ds, k[0], np.datetime64(k[1].replace(tzinfo=None), "ns")), todo))
        mid = _time.perf_counter()
        for (v, t), a in zip(todo, raw):
            if np.isnan(a).all():
                raise ValueError(f"{self.url}: {v} at {t:%Y-%m-%d %H:%M} is NaN everywhere (not published yet?)")
        self._cache.update({k: self._to_1deg(a) for k, a in zip(todo, raw)})
        self.seconds["fetch"] += mid - start
        self.seconds["regrid"] += _time.perf_counter() - mid
        return {k: self._cache[k] for k in keys}

    def snapshot(self, times: list[datetime], extra_vars: tuple[str, ...] = (), fallback: "Reader | None" = None,
                 fallback_lag: timedelta = timedelta(0), n_template: int = 0) -> xr.Dataset:
        """One batch with ``times`` (6-hourly, oldest first) in the WN2 layout. ``extra_vars``: target-only
        variables of the task (precipitation, cyclone fields), filled with NaN; the forward pass only
        needs them as a template. Input variables this store lacks come from ``fallback``, taken
        ``fallback_lag`` earlier (HRES has no SST: live, the newest ERA5T SST is ~6 days old); static
        fields from ``fallback`` without lag. ``self.borrowed`` lists what came from the fallback.
        The last ``n_template`` times are not read but NaN: the target time of a latent-only pass, where the
        model needs only its date (for the forcings), not its data."""
        own = tuple(v for v in LEVEL_VARS + SURFACE_VARS if v in self.ds)
        missing = tuple(v for v in LEVEL_VARS + SURFACE_VARS if v not in self.ds)
        own_static = tuple(v for v in STATIC_VARS if v in self.ds)
        missing_static = tuple(v for v in STATIC_VARS if v not in self.ds)
        if (missing or missing_static) and fallback is None:
            raise ValueError(f"{self.url} lacks {missing + missing_static}; pass a fallback reader")
        self.borrowed = missing + missing_static
        read = times[:len(times) - n_template]
        f = self.fields(read, own)
        if missing:
            got = fallback.fields([t - fallback_lag for t in read], missing)
            f.update({(v, t): got[v, t - fallback_lag] for v in missing for t in read})
        for t in times[len(read):]:
            for v in own + missing:
                f[v, t] = np.full_like(f[v, read[0]], np.nan)
        static = self.fields(times[:1], own_static)
        if missing_static:
            static.update(fallback.fields(times[:1], missing_static))
        coords = {
            "lat": grid.DST_LAT.astype(np.float32), "lon": grid.DST_LON.astype(np.float32), "level": np.array(LEVELS, np.int32),
            "time": np.array([np.timedelta64(int((t - times[0]).total_seconds() // 3600), "h") for t in times]).astype("timedelta64[ns]"),
            "datetime": (("batch", "time"), np.array([[np.datetime64(t.replace(tzinfo=None), "ns") for t in times]])),
        }
        data = {}
        for v in LEVEL_VARS:
            data[v] = (("batch", "time", "level", "lat", "lon"), np.stack([f[v, t] for t in times])[None])
        for v in SURFACE_VARS:
            data[v] = (("batch", "time", "lat", "lon"), np.stack([f[v, t] for t in times])[None])
        for v in STATIC_VARS:
            data[v] = (("lat", "lon"), static[v, times[0]])
        empty = np.full((1, len(times), len(grid.DST_LAT), len(grid.DST_LON)), np.nan, np.float32)
        for v in extra_vars:
            data.setdefault(v, (("batch", "time", "lat", "lon"), empty))
        return xr.Dataset(data, coords=coords)
