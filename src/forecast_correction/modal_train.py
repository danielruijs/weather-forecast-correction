"""Modal app for full-data runs (#12): build features and run ``fc-train`` commands on Modal.

Separate from the hourly data app (``modal_app.py``), so running this never touches its schedule.
Reads the raw data from the ``forecast-correction-raw`` Volume and writes features, runs and
TabPFN weights to ``forecast-correction-training`` (mounted as the data directory, so paths look like
``/data/features/...`` and ``/data/models/...``).

    uv run modal run -m forecast_correction.modal_train::build_features --start 2016-11 --end 2026-11
    uv run modal run --detach -m forecast_correction.modal_train::train --args "fit rolling_bias --months 2016-11:2024-11"
    uv run modal run --detach -m forecast_correction.modal_train::train_gpu --args "fit xgboost --months 2016-11:2024-11"
    uv run modal run --detach -m forecast_correction.modal_train::train_gpu --args "fit lstm --months 2016-11:2024-11"
    uv run modal volume ls forecast-correction-training /models
    uv run modal volume get forecast-correction-training /models/comparison/<id> data/models/comparison/

Monthly retraining (#15) runs on a schedule once this app is deployed (``modal run`` of the functions
above keeps working):

    uv run modal deploy -m forecast_correction.modal_train              # retrain on the 1st of every month
    uv run python -c "import modal; modal.Function.from_name('forecast-correction-train', 'retrain').spawn('2026-12')"

``--args`` is any ``fc-train`` command line. ``--detach`` keeps the run going after the terminal
closes. TabPFN needs its weights on the training Volume once (after ``fc-train tabpfn-download``
locally): ``uv run modal volume put forecast-correction-training data/pretrained/tabpfn /pretrained/tabpfn``.
"""

import warnings

import modal

from forecast_correction.config import git_commit


def _code_version() -> str:
    """The commit to bake into the image; loud when it cannot be found (no git or no checkout)."""
    version = git_commit()
    if version is None:
        warnings.warn("no git commit found: runs on this image record git_commit 'unknown'", stacklevel=2)
    return version or "unknown"

DATA = "/data"  # training Volume; FC_DATA_DIR → features/, models/, pretrained/tabpfn/
RAW = "/raw"  # raw Volume (holds raw/...); only read here, never committed

app = modal.App("forecast-correction-train")
raw = modal.Volume.from_name("forecast-correction-raw")
training = modal.Volume.from_name("forecast-correction-training", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.14")
    .uv_sync()
    .env({
        "FC_DATA_DIR": DATA,
        "FC_RAW_DIR": f"{RAW}/raw",
        "FC_DATA_VOLUME": "forecast-correction-training",
        # the code version, recorded in run.json and published_model.json (no git in the container, which
        # imports this file too); "-dirty" when the uploaded working tree has uncommitted code changes
        "FC_GIT_COMMIT": _code_version() if modal.is_local() else "",
    })
    .add_local_python_source("forecast_correction")
)
volumes = {DATA: training, RAW: raw}
DAY = 24 * 60 * 60  # Modal's maximum timeout


def _run(prog: str, args: str) -> None:
    """Run a CLI ``main`` with ``args`` as its command line; commit the training Volume even on failure."""
    import shlex
    import sys

    if prog == "fc-train":
        from forecast_correction.models.__main__ import main
    else:
        from forecast_correction.features.__main__ import main
    sys.argv = [prog, *shlex.split(args)]
    try:
        main()
    finally:
        training.commit()


# ~25 s and ~1.3 GB per month on Modal; months are independent, so build_features runs one container per year
@app.function(image=image, volumes=volumes, cpu=2, memory=8 * 1024, timeout=2 * 60 * 60)
def features(start: str, end: str) -> None:
    _run("fc-features", f"build --start {start} --end {end}")


@app.local_entrypoint()
def build_features(start: str, end: str) -> None:
    """Every month from ``start`` to ``end`` (YYYY-MM), one container per calendar year in parallel
    (~5 min for 2016-11 … 2026-11 instead of ~50 in one container)."""
    first, last = int(start[:4]), int(end[:4])
    years = [(start if y == first else f"{y}-01", end if y == last else f"{y}-12") for y in range(first, last + 1)]
    list(features.starmap(years))
    print(f"built {start} … {end} in {len(years)} containers")


# Peak memory measured on the full training range (8.76M train rows, smoke run 2026-12-06): loading
# the data ~43 GB, XGBoost 71 GB, LSTM/Transformer 118 GB, TabPFN 68 GB. Refit adds one year (~+12 %).
TRAIN_MEMORY = 128 * 1024
GPU_MEMORY = 192 * 1024


# baselines, compare, and refit/calibrate/predict of a baseline winner
@app.function(image=image, volumes=volumes, cpu=16, memory=TRAIN_MEMORY, timeout=DAY)
def train(args: str) -> None:
    _run("fc-train", args)


# XGBoost, LSTM, Transformer (and TabPFN), including refit/calibrate/predict of such a winner (train would fall back to CPU)
@app.function(image=image, volumes=volumes, gpu="L40S", cpu=8, memory=GPU_MEMORY, timeout=DAY)
def train_gpu(args: str) -> None:
    _run("fc-train", args)


# 06:00 UTC on the 1st: the hourly update has had the last month's outcomes for hours by then. max_containers=1:
# a month is never retrained twice at once (and a rerun of a published month does nothing).
@app.function(
    image=image, volumes=volumes, gpu="L40S", cpu=8, memory=GPU_MEMORY, timeout=DAY,
    schedule=modal.Cron("0 6 1 * *"), max_containers=1,
)
def retrain(month: str | None = None) -> None:
    """Rebuild the features of the month before ``month`` (YYYY-MM, default: this month) from the raw data
    the hourly update keeps current, then ``fc-train retrain --cutoff month``; the next hourly forecast
    uses the published version."""
    from datetime import UTC, datetime, timedelta

    month = month or f"{datetime.now(UTC):%Y-%m}"
    previous = f"{datetime.strptime(month, '%Y-%m') - timedelta(days=1):%Y-%m}"
    features.remote(previous, previous)
    training.reload()  # see the features that container committed
    _run("fc-train", f"retrain --cutoff {month}")
