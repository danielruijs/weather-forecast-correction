"""The feasibility check of #17 (go / no-go before scaling), runnable on Modal (``modal_wn2.py``) or locally
on CPU against local stores (``tests/wn2``).

``run`` measures one snapshot and writes ``report.json`` and ``latents.npz``; ``estimate`` extrapolates to
the full run and ``verdict`` applies the go / no-go criteria fixed in README.md. ``estimate``,
``verdict`` and ``latent_diff`` are numpy only (tested in the project environment); ``run`` needs the
JAX environment.
"""

import dataclasses
import json
import resource
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from forecast_correction.wn2 import ARCO, DEFAULT_SPLIT, HRES_END, HRES_T0, WB2_1DEG, WB2_END, grid

STEP = timedelta(hours=6)
# every 6-hourly snapshot from the first training month to the end of the test year, plus the t − 6 h input
FULL_RUN = (datetime(2016, 11, 1, tzinfo=UTC) - STEP, datetime(2026, 11, 22, 18, tzinfo=UTC))
SWEDEN = (53.0, 71.0, 8.0, 27.0)  # lat/lon box (with margin) whose mesh nodes are kept too
CHECKS = (("2m_temperature", None), ("mean_sea_level_pressure", None), ("geopotential", 500), ("temperature", 850))
K_NODES = 3
SST_LAG = timedelta(days=6)  # live, the newest ERA5T SST is ~6 days old

# go / no-go thresholds (README.md, fixed before the first run)
MAX_GPU_BYTES = 24e9  # one L4 / A10G
MAX_WALL_HOURS = 24.0
CONTAINERS = 20


@dataclasses.dataclass(frozen=True)
class Stores:
    era5: str = ARCO  # 0.25° (regridded) or 1°
    wb2: str = WB2_1DEG  # 1° ERA5, compared with our regrid
    hres: str = HRES_T0  # HRES analysis without SST and static fields
    wb2_end: datetime = WB2_END
    hres_end: datetime = HRES_END


def latent_diff(a, b) -> dict:
    """Per-row cosine similarity and relative distance ‖a − b‖ / ‖a‖ of two (n, d) arrays, summarised."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    rel = np.linalg.norm(a - b, axis=1) / np.linalg.norm(a, axis=1)
    return {"cosine_min": float(cos.min()), "cosine_median": float(np.median(cos)),
            "relative_diff_median": float(np.median(rel)), "relative_diff_max": float(rel.max())}


def n_snapshots(span: tuple[datetime, datetime] = FULL_RUN) -> int:
    return int((span[1] - span[0]) / STEP) + 1


def estimate(*, bytes_per_time: float, read_s_per_time: float, forward_s: float, n_stations: int, n_region: int,
             width: int, wb2_bytes_per_time: float | None = None, span: tuple[datetime, datetime] = FULL_RUN,
             wb2_end: datetime = WB2_END) -> dict:
    """The full run from one snapshot's measurements. Snapshots are processed in time order, so each time is
    read once (the t − 6 h input of one snapshot is the t of the previous)."""
    n = n_snapshots(span)
    out = {
        "span": [x.isoformat() for x in span], "snapshots_6h": n,
        "era5_read_tb_all_from_0p25": n * bytes_per_time / 1e12,
        "read_and_regrid_hours_one_container": n * read_s_per_time / 3600,
        "forward_hours_one_container": n * forward_s / 3600,
        "wall_hours": n * (read_s_per_time + forward_s) / 3600 / CONTAINERS, "containers": CONTAINERS,
        "stored_gb_station_latents_f16": n * n_stations * width * 2 / 1e9,
        "stored_gb_region_latents_f16": n * n_region * width * 2 / 1e9,
    }
    if wb2_bytes_per_time is not None:
        n_wb2 = max(0, min(n, int((wb2_end - span[0]) / STEP) + 1))
        out["era5_read_tb_wb2_until_end"] = (n_wb2 * wb2_bytes_per_time + (n - n_wb2) * bytes_per_time) / 1e12
    return out


def verdict(report: dict) -> dict:
    """The README's go / no-go criteria. A criterion that could not be measured is None (not a pass)."""
    fwd, checks = report["forward"], report["forecast_rmse_6h"]
    gpu = fwd.get("gpu_peak_bytes")
    c1 = bool(fwd["latents_finite"] and fwd["latents_deterministic"] and (gpu is None or gpu <= MAX_GPU_BYTES))
    c2 = all(v["model"] < v["persistence"] for v in checks.values())
    c3 = report["full_run_estimate"]["wall_hours"] <= MAX_WALL_HOURS
    comp = report.get("comparisons", {})
    if "hres_analysis" in comp and "era5_6h_earlier" in comp:
        c4 = (comp["hres_analysis"]["station_latents"]["relative_diff_median"]
              < comp["era5_6h_earlier"]["station_latents"]["relative_diff_median"])
    else:
        c4 = None
    out = {
        "1_runs_on_24gb_gpu": {"pass": c1 if report.get("backend") == "gpu" else None, "gpu_peak_bytes": gpu,
                               "finite": fwd["latents_finite"], "deterministic": fwd["latents_deterministic"]},
        "2_forecast_beats_persistence": {"pass": c2, **{k: v["model"] < v["persistence"] for k, v in checks.items()}},
        "3_full_run_within_a_day": {"pass": c3, "wall_hours": report["full_run_estimate"]["wall_hours"],
                                    "containers": CONTAINERS, "cost": "check against Modal prices by hand"},
        "4_hres_closer_than_6h_of_weather": {"pass": c4},
    }
    out["go"] = all(v["pass"] for k, v in out.items() if k[0] in "123")  # 4 decides live use, not the offline run
    return out


def _forecast_checks(forecast, truth_snap) -> dict:
    """Area-weighted RMSE of the +6 h forecast and of persistence (t) against the snapshot's t + 6 h."""
    res = {}
    lat = truth_snap["lat"].values
    for var, level in CHECKS:
        sel = (lambda da: da.sel(level=level)) if level else (lambda da: da)
        pred = sel(forecast[var].isel(batch=0, time=0)).values
        truth, persist = (sel(truth_snap[var].isel(batch=0, time=i)).values for i in (2, 1))
        res[f"{var}{'@' + str(level) if level else ''}"] = {
            "model": grid.weighted_rmse(pred, truth, lat), "persistence": grid.weighted_rmse(persist, truth, lat)}
    return res


def _versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for p in ("jax", "jaxlib", "dm-haiku", "xarray", "zarr", "gcsfs", "weathernext", "gdm-xarray-jax"):
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = None
    return out


def _net_bytes() -> int:
    import psutil

    return psutil.net_io_counters().bytes_recv


def run(issue: datetime, stations: list[dict], out_dir: Path, *, split: str = DEFAULT_SPLIT, stores: Stores = Stores(),
        cache_dir: Path | None = None, compare_wb2: bool = True, compare_hres: bool = True,
        net_bytes: Callable[[], int] = _net_bytes, mini=None) -> dict:
    """Measure one snapshot at ``issue`` (a synoptic time); ``stations``: dicts with station_id, lat, lon.
    ``mini``: an already loaded ``model.Mini`` (tests share one); its load is then not measured."""
    import jax

    from forecast_correction.wn2 import era5, model

    t = issue if issue.tzinfo else issue.replace(tzinfo=UTC)
    if t.hour % 6 or t.minute or t.second:
        raise ValueError("issue must be a synoptic time (00, 06, 12, 18 UTC)")
    times = [t - STEP, t, t + STEP]
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"issue": t.isoformat(), "split": split, "device": jax.devices()[0].device_kind,
                    "backend": jax.default_backend(), "versions": _versions(), "stores": dataclasses.asdict(stores)}
    report["stores"] = {k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in report["stores"].items()}

    # 1. model
    n0, start = net_bytes(), time.perf_counter()
    m = mini if mini is not None else model.Mini(split, cache_dir=cache_dir)
    report["model"] = {"load_s": time.perf_counter() - start, "download_bytes": net_bytes() - n0, "attention": m.attention,
                       "weights_bytes": m.weights_bytes,
                       "n_params": int(sum(x.size for x in jax.tree_util.tree_leaves(m.params))),
                       "mesh_nodes": len(m.node_lat), "node_lat_range": [float(m.node_lat.min()), float(m.node_lat.max())]}
    # degrees, not radians: the mesh has no node on the poles, the highest is at ±88.6°
    if not (45 < np.abs(m.node_lat).max() <= 90 and 180 < m.node_lon.max() < 360):
        raise ValueError(f"mesh latitudes are not in degrees: {report['model']['node_lat_range']}")

    reader = era5.Reader(stores.era5)
    readers = [reader]
    try:
        # 2. the snapshot
        n0, start = net_bytes(), time.perf_counter()
        snap = reader.snapshot(times, m.target_only_variables)
        report["era5"] = {"times": [x.isoformat() for x in times], "regridded": reader.regrid, "read_bytes": net_bytes() - n0,
                          "wall_s": time.perf_counter() - start, **{f"{k}_s": v for k, v in reader.seconds.items()}}
        report["era5"]["bytes_per_time"] = report["era5"]["read_bytes"] / len(times)

        # 3. forward pass: the first call compiles, the second is the steady cost per snapshot
        batch = m.split_batch(snap)
        first = m.run(*batch)
        second = m.run(*batch)
        report["forward"] = {"first_s": first.seconds, "steady_s": second.seconds, "gpu_peak_bytes": model.gpu_peak_bytes(),
                             "host_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if _is_mac() else 1024),
                             "latent_shape": list(second.latents.shape),
                             "latents_deterministic": bool(np.array_equal(first.latents, second.latents)),
                             "latents_run_to_run": latent_diff(first.latents, second.latents),
                             "latents_finite": bool(np.isfinite(second.latents).all())}
        report["forecast_rmse_6h"] = _forecast_checks(second.forecast, snap)

        # 4. station latents: k nearest nodes, inverse-distance weighted; plus every node in the Sweden box
        ids = np.array([s["station_id"] for s in stations])
        idx, w, dist = grid.nearest_nodes(m.node_lat, m.node_lon, [s["lat"] for s in stations], [s["lon"] for s in stations], k=K_NODES)
        lon360 = m.node_lon % 360
        box = np.where((m.node_lat >= SWEDEN[0]) & (m.node_lat <= SWEDEN[1]) & (lon360 >= SWEDEN[2]) & (lon360 <= SWEDEN[3]))[0]
        ours = grid.combine(second.latents, idx, w)
        report["stations"] = {"n": len(ids), "k": K_NODES, "region_nodes": len(box),
                              "nearest_node_km": {"median": float(np.median(dist[:, 0])), "max": float(dist[:, 0].max())}}
        arrays = {"station_id": ids, "node_index": idx, "node_weight": w, "node_km": dist, "region_node_index": box,
                  "region_node_lat": m.node_lat[box], "region_node_lon": m.node_lon[box],
                  "station_latents": ours.astype(np.float16), "region_latents": second.latents[box].astype(np.float16)}

        # 5. how far the station latents move with other inputs. Scale: the latents 6 h earlier (real weather
        # change). Inputs: 1° ERA5 from WeatherBench2 (our regrid vs theirs) and the HRES analysis (the live input).
        lat = snap["lat"].values

        def compare(other_snap, label: str) -> dict:
            res = {"fields_rmse_over_std": {}}
            for var in era5.LEVEL_VARS + era5.SURFACE_VARS:
                a, b = snap[var].isel(batch=0, time=1).values, other_snap[var].isel(batch=0, time=1).values
                res["fields_rmse_over_std"][var] = grid.weighted_rmse(b, a, lat) / float(np.nanstd(a))
            out = m.run(*m.split_batch(other_snap))
            res["forecast_rmse_6h"] = _forecast_checks(out.forecast, snap)  # always against the main store's t + 6 h
            other = grid.combine(out.latents, idx, w)
            res["station_latents"] = latent_diff(ours, other)
            arrays[f"station_latents_{label}"] = other.astype(np.float16)
            return res

        earlier = m.run(*m.split_batch(reader.snapshot([x - STEP for x in times], m.target_only_variables)))
        report["comparisons"] = {"era5_6h_earlier": {"station_latents": latent_diff(ours, grid.combine(earlier.latents, idx, w))}}
        if compare_wb2 and times[-1] <= stores.wb2_end:
            wb = era5.Reader(stores.wb2)
            readers.append(wb)
            n0 = net_bytes()
            snap_wb = wb.snapshot(times, m.target_only_variables)
            report["comparisons"]["wb2_1deg"] = {"bytes_per_time": (net_bytes() - n0) / len(times), **compare(snap_wb, "wb2")}
        if compare_hres and times[-1] <= stores.hres_end:
            hres = era5.Reader(stores.hres)
            readers.append(hres)
            n0 = net_bytes()
            snap_hres = hres.snapshot(times, m.target_only_variables, fallback=reader, fallback_lag=SST_LAG)
            report["comparisons"]["hres_analysis"] = {"from_era5": list(hres.borrowed), "sst_lag_days": SST_LAG.days,
                                                      "bytes_per_time": (net_bytes() - n0) / len(times),
                                                      **compare(snap_hres, "hres")}

        # 6. the full run, and the go / no-go
        wb2 = report["comparisons"].get("wb2_1deg")
        report["full_run_estimate"] = estimate(
            bytes_per_time=report["era5"]["bytes_per_time"],
            read_s_per_time=(report["era5"]["fetch_s"] + report["era5"]["regrid_s"]) / len(times),
            forward_s=second.seconds, n_stations=len(ids), n_region=len(box), width=second.latents.shape[1],
            wb2_bytes_per_time=wb2["bytes_per_time"] if wb2 else None, wb2_end=stores.wb2_end)
        report["verdict"] = verdict(report)

    finally:  # also when a step fails (e.g. an unpublished hour): no thread pools left behind
        for r in readers:
            r.close()
    np.savez_compressed(out_dir / "latents.npz", **arrays)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    return report


def _is_mac() -> bool:
    import sys

    return sys.platform == "darwin"  # ru_maxrss is bytes on macOS, kilobytes on Linux
