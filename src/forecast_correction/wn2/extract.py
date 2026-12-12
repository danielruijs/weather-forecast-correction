"""Step 2 of #17: WN2-Mini latents for every 6-hourly snapshot, one file per month.

A **snapshot** ``s`` (00/06/12/18 UTC) is the model run on ERA5 at ``s − 6 h`` and ``s``; its latents describe
the atmosphere at ``s``. Which snapshot an issue time may use is decided later, when the head's training
rows are built (the point-in-time rule in README.md: ``s + L ≤ t``); here every snapshot is extracted.

- Source: WeatherBench2's 1° ERA5 while it covers both inputs (``s ≤ WB2_END``), ARCO-ERA5 0.25° after. The
  feasibility run measured the two giving the same station latents to 0.1 %. Both inputs of a snapshot come
  from the same store.
- Output: ``<out>/<YYYY-MM>.npz`` with the station latents (inverse-distance mix of the 3 nearest mesh nodes)
  and every mesh node of the Sweden region (which contains all station nodes, so other station weightings can
  be derived without rerunning the model); ``<YYYY-MM>.json`` with timings. Written atomically; a month already
  on disk is skipped, so a failed or repeated run is safe to restart.

The helpers here are numpy only; ``extract_snapshots`` / ``extract_month`` need the JAX environment.
"""

import json
import os
import time as _time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from forecast_correction.wn2 import ARCO, DEFAULT_SPLIT, K_NODES, REGION, STEP, WB2_1DEG, WB2_END, atomic_write, grid

# snapshots from a day before the first training month (an issue time uses a snapshot from up to ~15 h
# earlier) to the end of the test year
SPAN = (datetime(2016, 10, 31, tzinfo=UTC), datetime(2026, 11, 22, 18, tzinfo=UTC))
SEED = 0
FORMAT = 1  # bump when the file layout changes


def version_name(split: str = DEFAULT_SPLIT, seed: int = SEED) -> str:
    return f"mini{split}_seed{seed}"


def months(span: tuple[datetime, datetime] = SPAN) -> list[str]:
    """``YYYY-MM`` of every month the span touches."""
    out, y, m = [], span[0].year, span[0].month
    while (y, m) <= (span[1].year, span[1].month):
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def snapshot_times(month: str, span: tuple[datetime, datetime] = SPAN) -> list[datetime]:
    """The synoptic times of ``month`` inside ``span``."""
    y, m = map(int, month.split("-"))
    t = datetime(y, m, 1, tzinfo=UTC)
    end = datetime(y + (m == 12), m % 12 + 1, 1, tzinfo=UTC)
    out = []
    while t < end:
        if span[0] <= t <= span[1]:
            out.append(t)
        t += STEP
    return out


def source_for(s: datetime, wb2_end: datetime = WB2_END) -> str:
    """``wb2`` while WeatherBench2's 1° copy covers the snapshot (both its inputs), else ``arco``."""
    return "wb2" if s <= wb2_end else "arco"


def region_nodes(node_lat, node_lon, station_node_index, box=REGION) -> np.ndarray:
    """Mesh nodes in ``box`` plus any station node outside it, sorted."""
    lon360 = np.asarray(node_lon) % 360
    inside = np.where((node_lat >= box[0]) & (node_lat <= box[1]) & (lon360 >= box[2]) & (lon360 <= box[3]))[0]
    return np.union1d(inside, np.asarray(station_node_index).ravel())


def extract_snapshots(snaps: list[datetime], stations: list[dict], mini, readers: dict, *,
                      wb2_end: datetime = WB2_END) -> dict:
    """Latents for ``snaps`` (ascending). ``readers``: ``{"wb2": Reader, "arco": Reader}`` (only those used
    are needed). The next snapshot is read while the model runs the current one."""
    idx, w, dist = grid.nearest_nodes(mini.node_lat, mini.node_lon, [s["lat"] for s in stations],
                                      [s["lon"] for s in stations], k=K_NODES)
    region = region_nodes(mini.node_lat, mini.node_lon, idx)
    extra = mini.target_only_variables
    secs = {"read_wait": 0.0, "forward": 0.0}

    def read(s: datetime):
        r = readers[source_for(s, wb2_end)]
        r.forget(s - STEP)
        return r.snapshot([s - STEP, s, s + STEP], extra, n_template=1)

    station_lat, region_lat, sources = [], [], []
    with ThreadPoolExecutor(1) as pool:
        nxt = pool.submit(read, snaps[0])
        for i, s in enumerate(snaps):
            start = _time.perf_counter()
            snap = nxt.result()
            secs["read_wait"] += _time.perf_counter() - start
            if i + 1 < len(snaps):
                nxt = pool.submit(read, snaps[i + 1])
            out = mini.run(*mini.split_batch(snap))
            secs["forward"] += out.seconds
            if not np.isfinite(out.latents).all():
                raise ValueError(f"non-finite latents at {s:%Y-%m-%d %H:%M}")
            station_lat.append(grid.combine(out.latents, idx, w).astype(np.float16))
            region_lat.append(out.latents[region].astype(np.float16))
            sources.append(source_for(s, wb2_end))
            if (i + 1) % 24 == 0 or i + 1 == len(snaps):
                print(f"{s:%Y-%m-%d %H:%M} {sources[-1]}: {i + 1}/{len(snaps)} snapshots, forward {secs['forward']:.0f} s, "
                      f"waited for reads {secs['read_wait']:.0f} s", flush=True)
    return {
        "times": np.array([np.datetime64(s.replace(tzinfo=None), "ns") for s in snaps]),
        "source": np.array(sources), "station_id": np.array([s["station_id"] for s in stations]),
        "node_index": idx, "node_weight": w, "node_km": dist, "station_latents": np.stack(station_lat),
        "region_node_index": region, "region_node_lat": mini.node_lat[region], "region_node_lon": mini.node_lon[region],
        "region_latents": np.stack(region_lat), "seconds": secs,
    }


def extract_month(month: str, stations: list[dict], out_dir: Path, mini, *, force: bool = False,
                  stores: dict | None = None, wb2_end: datetime = WB2_END,
                  span: tuple[datetime, datetime] = SPAN, meta: dict | None = None) -> dict:
    """Extract one month into ``out_dir/<month>.npz`` (+ ``.json``); skip it if done unless ``force``."""
    from forecast_correction.wn2 import era5

    out_dir.mkdir(parents=True, exist_ok=True)
    path, info_path = out_dir / f"{month}.npz", out_dir / f"{month}.json"
    if path.exists() and info_path.exists() and not force:
        return {"month": month, "skipped": True, **json.loads(info_path.read_text())}
    snaps = snapshot_times(month, span)
    stores = stores or {"wb2": WB2_1DEG, "arco": ARCO}
    used = sorted({source_for(s, wb2_end) for s in snaps})
    start = _time.perf_counter()
    readers = {name: era5.Reader(stores[name]) for name in used}
    try:
        res = extract_snapshots(snaps, stations, mini, readers, wb2_end=wb2_end)
    finally:
        for r in readers.values():
            r.close()
    secs = res.pop("seconds")
    info = {"month": month, "snapshots": len(snaps), "first": snaps[0].isoformat(), "last": snaps[-1].isoformat(),
            "sources": {k: int((res["source"] == k).sum()) for k in used}, "wall_s": _time.perf_counter() - start,
            **{f"{k}_s": v for k, v in secs.items()}, "format": FORMAT, **(meta or {})}
    def save(p: Path) -> None:
        with p.open("wb") as fh:
            np.savez(fh, **res)

    atomic_write(path, save)
    atomic_write(info_path, lambda p: p.write_text(json.dumps(info, indent=2)))
    return {"month": month, "skipped": False, **info}


# arrays the same in every monthly file (checked where it matters) and arrays per snapshot time
PER_FILE = ("station_id", "node_index", "node_weight", "node_km", "region_node_index", "region_node_lat", "region_node_lon")
PER_TIME = ("times", "source", "station_latents", "region_latents")
MUST_MATCH = ("station_id", "node_index", "region_node_index")


def load(out_dir: Path, month_names: list[str] | None = None, keys: tuple[str, ...] = PER_FILE + PER_TIME) -> dict:
    """``keys`` of the monthly files (all of them by default), concatenated in time order: the per-file arrays from the
    first file (stations and nodes must match in every file), the per-time arrays joined. Raises if a file is
    missing, stations or nodes differ, or times are not strictly increasing."""
    files = sorted(out_dir.glob("*.npz")) if month_names is None else [out_dir / f"{m}.npz" for m in month_names]
    if not files:
        raise FileNotFoundError(f"no latent files in {out_dir}")
    out: dict = {}
    joined: dict[str, list] = {k: [] for k in keys if k in PER_TIME}
    for f in files:
        with np.load(f) as z:
            for k in keys:
                if k in joined:
                    joined[k].append(z[k])
                elif k not in out:
                    out[k] = z[k]
                elif k in MUST_MATCH and not np.array_equal(z[k], out[k]):
                    raise ValueError(f"{f.name}: {k} differs from {files[0].name}")
    out.update({k: np.concatenate(v) for k, v in joined.items()})
    if "times" in out and np.any(np.diff(out["times"].astype("datetime64[ns]").astype(np.int64)) <= 0):
        raise ValueError("latent times are not strictly increasing across files")
    return out
