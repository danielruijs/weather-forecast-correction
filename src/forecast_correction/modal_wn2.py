"""Modal app for the WeatherNext 2 extension (#17): the feasibility check, then the latents for every snapshot.

    uv run modal run -m forecast_correction.modal_wn2::main                                  # feasibility, 2022-12-01 12Z
    uv run modal run -m forecast_correction.modal_wn2::main --issue 2025-12-01T12:00         # no WB2/HRES comparison after 2022
    uv run modal deploy -m forecast_correction.modal_wn2                                     # once, and after code changes
    uv run python -m forecast_correction.modal_wn2 --start 2023-01 --end 2023-01             # pilot month
    uv run python -m forecast_correction.modal_wn2                                           # every month (≤ 20 GPUs)

**Feasibility:** one GPU container runs ``wn2.feasibility.run`` (what it measures: ``wn2/README.md``). Results go
to ``/wn2/feasibility/<run_id>/`` on the training Volume and the report also to ``data/wn2/feasibility/<run_id>/``.

**Head report and dashboard** (project image): ``wn2_report`` scores the heads (``/wn2/head/report.*``), then
``wn2_dashboard`` writes the dashboard entries; ``refresh_dashboard`` rewrites them daily (slim image).

    uv run modal run -m forecast_correction.modal_wn2::wn2_report
    uv run modal run -m forecast_correction.modal_wn2::wn2_dashboard

**Extraction:** one spawned call per month on the deployed app runs ``wn2.extract.extract_month`` → ``/wn2/latents/<version>/<YYYY-MM>.npz``
(+ ``.json``) on the training Volume; months already there are skipped (``--force`` redoes them). The summary goes to
``data/wn2/latents/<version>/manifest.json`` locally. Weights are cached on the Volume under ``/pretrained/wn2/``.

Own image (Python 3.12, JAX with CUDA, ``weathernext`` v0.3.0, ``wn2/requirements.txt``), separate from
the project's 3.14 environment.
"""

import json
import warnings
from datetime import UTC, datetime
from pathlib import Path

import modal

from forecast_correction.config import git_commit
from forecast_correction.wn2 import DEFAULT_SPLIT, HEAD_DIR

DATA = "/data"  # training Volume
WEATHERNEXT = "git+https://github.com/google-deepmind/weathernext.git@v0.3.0"  # commit 89c4b2a
REQUIREMENTS = Path(__file__).parent / "wn2" / "requirements.txt"
GPU = "L4"  # 24 GB; DeepMind's README says Mini inference fits a 16 GB P100
DAY = 24 * 60 * 60



def _stations() -> list[dict]:
    """The stations (id, lat, lon) from the local raw data, for the remote functions."""
    import polars as pl

    from forecast_correction.config import SMHI_DIR

    return pl.read_parquet(SMHI_DIR / "stations.parquet").select("station_id", "lat", "lon").to_dicts()


def _code_version() -> str:
    version = git_commit()
    if version is None:
        warnings.warn("no git commit found: latents record git_commit 'unknown'", stacklevel=2)
    return version or "unknown"


app = modal.App("forecast-correction-wn2")
training = modal.Volume.from_name("forecast-correction-training", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install_from_requirements(str(REQUIREMENTS))
    .pip_install("jax[cuda12]")
    .run_commands(f"pip install --no-deps '{WEATHERNEXT}'")
    .env({
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",  # so the peak GPU memory is what the model uses
        # without it the GNN's scatter-adds sum in a different order on each GPU run, so the same input gave
        # latents that were not bit-identical (first run, 2026-12-10); deterministic ops make them reproducible
        "XLA_FLAGS": "--xla_gpu_deterministic_ops=true",
        "FC_GIT_COMMIT": _code_version() if modal.is_local() else "",
    })
    .add_local_python_source("forecast_correction")
)


@app.function(image=image, volumes={DATA: training}, gpu=GPU, cpu=8, memory=32 * 1024, timeout=60 * 60)
def feasibility(issue: str, stations: list[dict], split: str = DEFAULT_SPLIT, compare_wb2: bool = True,
                compare_hres: bool = True) -> dict:
    from forecast_correction.wn2 import feasibility as f

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    try:
        report = f.run(datetime.fromisoformat(issue), stations, Path(DATA) / "wn2" / "feasibility" / run_id, split=split,
                       cache_dir=Path(DATA) / "pretrained" / "wn2", compare_wb2=compare_wb2, compare_hres=compare_hres)
    finally:
        training.commit()  # the weights cache, and whatever was written
    return {"run_id": run_id, **report}


@app.local_entrypoint()
def main(issue: str = "2022-12-01T12:00", split: str = DEFAULT_SPLIT, compare_wb2: bool = True, compare_hres: bool = True) -> None:
    from forecast_correction.config import DATA_DIR

    stations = _stations()
    report = feasibility.remote(issue, stations, split, compare_wb2, compare_hres)
    out = DATA_DIR / "wn2" / "feasibility" / report["run_id"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"go: {report['verdict']['go']} → {out / 'report.json'}; latents on the training Volume under "
          f"/wn2/feasibility/{report['run_id']}/")


@app.cls(image=image, volumes={DATA: training}, gpu=GPU, cpu=8, memory=32 * 1024, timeout=3 * 60 * 60,
         max_containers=20, retries=modal.Retries(max_retries=2, initial_delay=30.0))
class Extractor:
    """One container loads the model once and extracts months handed to it (a month: ~124 snapshots)."""

    split: str = modal.parameter(default=DEFAULT_SPLIT)

    @modal.enter()
    def load(self) -> None:
        import os

        import jax

        from forecast_correction.wn2 import model

        self.mini = model.Mini(self.split, cache_dir=Path(DATA) / "pretrained" / "wn2")
        self.meta = {"split": self.split, "seed": 0, "attention": self.mini.attention, "device": jax.devices()[0].device_kind,
                     "xla_flags": os.environ.get("XLA_FLAGS", ""), "git_commit": os.environ.get("FC_GIT_COMMIT") or "unknown"}

    @modal.method()
    def month(self, month: str, stations: list[dict], force: bool = False) -> dict:
        from forecast_correction.wn2 import extract

        out = Path(DATA) / "wn2" / "latents" / extract.version_name(self.split)
        try:
            return extract.extract_month(month, stations, out, self.mini, force=force, meta=self.meta)
        finally:
            training.commit()


def spawn_extraction(start: str = "", end: str = "", split: str = DEFAULT_SPLIT, force: bool = False) -> None:
    """Spawn one call per month on the **deployed** app and collect the results. The calls run on their own:
    if this client stops, they finish anyway, and running this again skips the months already written.
    (``modal run`` + ``starmap`` cancelled long months when the client's map ended, 2026-12-10.)"""
    from forecast_correction.config import DATA_DIR
    from forecast_correction.wn2 import extract

    stations = _stations()
    todo = [m for m in extract.months() if (not start or m >= start) and (not end or m <= end)]
    if not todo:
        raise SystemExit(f"no months between {start or 'the start'} and {end or 'the end'} in {extract.months()[0]} … {extract.months()[-1]}")
    print(f"{len(todo)} months {todo[0]} … {todo[-1]}, {len(stations)} stations, version {extract.version_name(split)}", flush=True)
    worker = modal.Cls.from_name(app.name, "Extractor")(split=split)
    calls = {m: worker.month.spawn(m, stations, force) for m in todo}
    done, failed = [], {}
    for m, call in calls.items():
        try:
            r = call.get(timeout=DAY)
            done.append(r)
            what = "skipped" if r["skipped"] else f"{r['snapshots']} snapshots in {r['wall_s']:.0f} s"
            print(f"{m}: {what}", flush=True)
        except Exception as e:  # noqa: BLE001  (one month failing must not lose the others' results)
            failed[m] = repr(e)
            print(f"{m}: FAILED {e!r}", flush=True)
    out = DATA_DIR / "wn2" / "latents" / extract.version_name(split)
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps({"months": done, "failed": failed}, indent=2, default=str))
    new = [r for r in done if not r["skipped"]]
    if new:
        n = sum(r["snapshots"] for r in new)
        print(f"extracted {len(new)} months, {n} snapshots; per snapshot: forward {sum(r['forward_s'] for r in new) / n:.2f} s, "
              f"waiting for reads {sum(r['read_wait_s'] for r in new) / n:.2f} s; {sum(r['wall_s'] for r in new) / 3600:.2f} container-hours")
    print(f"skipped (already done): {len(done) - len(new)}; failed: {len(failed)} {sorted(failed)} → {out / 'manifest.json'}")



# The head report and the dashboard entries run in the project's environment (Python 3.14, polars), the same image
# modal_train.py builds; they read the runs from the training Volume.
project_image = (
    modal.Image.debian_slim(python_version="3.14")
    .uv_sync()
    .env({"FC_DATA_DIR": DATA, "FC_GIT_COMMIT": _code_version() if modal.is_local() else ""})
    .add_local_python_source("forecast_correction")
)


@app.function(image=project_image, volumes={DATA: training}, cpu=8, memory=96 * 1024, timeout=2 * 60 * 60)
def wn2_report() -> str:
    """Score the heads and their controls against the core candidates (``wn2/head_report.py``) → ``/wn2/head/report.*``."""
    from forecast_correction.wn2.head_report import report

    try:
        report(Path(DATA) / HEAD_DIR)
    finally:
        training.commit()
    return (Path(DATA) / HEAD_DIR / "report.md").read_text()


@app.function(image=project_image, volumes={DATA: training}, cpu=4, memory=32 * 1024, timeout=60 * 60)
def wn2_dashboard() -> dict:
    """The offline evaluation into the dashboard cache ("wn2", "wn2:station:<id>"; contract in dashboard.py) and
    ``/wn2/head/dashboard.json`` (what the daily refresh rewrites). Run after ``wn2_report``."""
    from forecast_correction.config import DICT_NAME
    from forecast_correction.wn2.dashboard_entries import build_entries

    head = Path(DATA) / HEAD_DIR
    entries = build_entries(Path(DATA) / "models", json.loads((head / "report.json").read_text()))
    (head / "dashboard.json").write_text(json.dumps(entries, indent=2, allow_nan=False))
    training.commit()
    modal.Dict.from_name(DICT_NAME, create_if_missing=True).update(entries)
    return {"keys": len(entries), "head": entries["wn2"]["head"], "stations": entries["wn2"]["stations"]}


# Modal Dict entries expire after 7 days without reads or writes, and the hourly predictor rewrites only its own keys:
# rewrite the WN2 entries daily from the copy wn2_dashboard saved. No GPU, no JAX: a slim image.
refresh_image = modal.Image.debian_slim(python_version="3.12").add_local_python_source("forecast_correction")


@app.function(image=refresh_image, volumes={DATA: training}, schedule=modal.Period(days=1), timeout=10 * 60)
def refresh_dashboard() -> int:
    from forecast_correction.config import DICT_NAME
    from forecast_correction.wn2.dashboard_refresh import refresh

    n = refresh(Path(DATA) / HEAD_DIR / "dashboard.json", modal.Dict.from_name(DICT_NAME, create_if_missing=True))
    print(f"rewrote {n} WN2 dashboard entries")
    return n


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="spawn the latent extraction on the deployed app (modal deploy first)")
    ap.add_argument("--start", default="")
    ap.add_argument("--end", default="")
    ap.add_argument("--split", default=DEFAULT_SPLIT)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    spawn_extraction(a.start, a.end, a.split, a.force)
