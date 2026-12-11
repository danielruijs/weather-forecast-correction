"""Modal app: hourly update of the raw data on the ``forecast-correction-raw`` Volume, then the hourly forecast issue (#13).

History is not downloaded on Modal: it is fetched locally with ``fc-data`` and uploaded once
(see ``data/README.md``). The update only adds what's new. When it completes it starts ``predict``:
features for the hour, the newest
published model, the forecasts archived on ``forecast-correction-predictions`` and then the dashboard
cache (``live.py``). A failed ``predict`` leaves the cache as it was, so the dashboard shows the last
successful forecast as stale.

    uv run modal deploy -m forecast_correction.modal_app        # start the hourly schedule

To run an update now, trigger the deployed function (``modal run ...::update`` would start a
separate app that can overlap the scheduled run):

    uv run python -c "import modal; modal.Function.from_name('forecast-correction', 'update').remote()"
    uv run python -c "import modal; print(modal.Function.from_name('forecast-correction', 'predict').remote())"
    uv run python -c "import modal; print(modal.Function.from_name('forecast-correction', 'predict').remote('2026-12-08T22:00Z'))"  # replay

Replaying an hour keeps the forecast issued first and only attaches observations.
"""

import logging

import modal

from forecast_correction.config import DICT_NAME

DATA = "/data"  # Volume mount; FC_DATA_DIR points here, so files land in /data/raw/...
TRAIN = "/train"  # training Volume (published model and its weights), read only
PREDICTIONS = "/predictions"  # issued forecasts and their observations

app = modal.App("forecast-correction")
raw = modal.Volume.from_name("forecast-correction-raw", create_if_missing=True)
training = modal.Volume.from_name("forecast-correction-training")
predictions = modal.Volume.from_name("forecast-correction-predictions", create_if_missing=True)
dashboard = modal.Dict.from_name(DICT_NAME, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.14")
    .uv_sync()
    .env({"FC_DATA_DIR": DATA, "FC_MODELS_DIR": f"{TRAIN}/models", "FC_PREDICTIONS_DIR": PREDICTIONS})
    .add_local_python_source("forecast_correction")
)


# On the hour: a live MEPS run is complete ~2 h 25 min after its start, so the first update after
# it lands ~3 h after the start, matching AVAILABILITY_DELAY. max_containers=1: never two updates
# writing the same monthly files at once.
@app.function(image=image, volumes={DATA: raw}, schedule=modal.Cron("0 * * * *"), timeout=50 * 60, max_containers=1)
def update() -> dict[str, int]:
    from forecast_correction.data import meps, smhi

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    smhi.update_observations()
    raw.commit()  # observations are saved even if the MEPS step fails
    counts = meps.update_forecasts()
    raw.commit()
    predict.spawn()  # only after a complete update; a failed one leaves the last forecast up, shown as stale
    return counts


# max_containers=1: one issue at a time, so two never race on the archive or the cache
@app.function(
    image=image,
    volumes={DATA: raw.read_only(), TRAIN: training.read_only(), PREDICTIONS: predictions},
    cpu=2,
    memory=8 * 1024,
    timeout=20 * 60,
    max_containers=1,
)
def predict(issue_time: str | None = None) -> dict:
    """Issue the hour (default: now), archive it, then refresh the dashboard cache from the archive."""
    from datetime import UTC, datetime

    from forecast_correction import live
    from forecast_correction.data.smhi import load_stations

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    raw.reload()  # see the update that just finished, also in a warm container
    training.reload()  # and a model published since
    result = live.issue_hour(datetime.fromisoformat(issue_time) if issue_time else datetime.now(UTC))
    predictions.commit()  # the issued forecasts are durable before the cache shows them
    entries = live.latest_entries(load_stations())
    dashboard.update(entries)
    logging.info("issued %s", result)
    return result
