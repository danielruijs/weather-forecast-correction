"""Modal app for the WeatherNext 2 extension (#17): the feasibility check (go / no-go) before any scaling.

    uv run modal run -m forecast_correction.modal_wn2                                  # 2022-12-01 12Z, Mini_<2023
    uv run modal run -m forecast_correction.modal_wn2 --issue 2025-12-01T12:00         # no WB2/HRES comparison after 2022

One GPU container runs ``wn2.feasibility.run`` (what it measures: ``wn2/README.md``). Results go to
``/wn2/feasibility/<run_id>/`` on the training Volume (``report.json``, ``latents.npz``) and the report
also to ``data/wn2/feasibility/<run_id>/report.json`` locally. Weights are cached on the Volume under
``/pretrained/wn2/``.

Own image (Python 3.12, JAX with CUDA, ``weathernext`` v0.3.0, ``wn2/requirements.txt``), separate from
the project's 3.14 environment.
"""

import json
from datetime import UTC, datetime
from pathlib import Path

import modal

from forecast_correction.wn2 import DEFAULT_SPLIT

DATA = "/data"  # training Volume
WEATHERNEXT = "git+https://github.com/google-deepmind/weathernext.git@v0.3.0"  # commit 89c4b2a
REQUIREMENTS = Path(__file__).parent / "wn2" / "requirements.txt"
GPU = "L4"  # 24 GB; DeepMind's README says Mini inference fits a 16 GB P100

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
    import polars as pl

    from forecast_correction.config import DATA_DIR, SMHI_DIR

    stations = pl.read_parquet(SMHI_DIR / "stations.parquet").select("station_id", "lat", "lon").to_dicts()
    report = feasibility.remote(issue, stations, split, compare_wb2, compare_hres)
    out = DATA_DIR / "wn2" / "feasibility" / report["run_id"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"go: {report['verdict']['go']} → {out / 'report.json'}; latents on the training Volume under "
          f"/wn2/feasibility/{report['run_id']}/")
