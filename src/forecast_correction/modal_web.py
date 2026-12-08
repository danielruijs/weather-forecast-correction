"""Modal app for the station forecast dashboard (#14): FastAPI over the dashboard cache.

Separate from the hourly data app (``modal_app.py``), so deploying the dashboard never redeploys its
schedule. The page only reads the Modal Dict that the hourly predictor (#13) fills; the cache contract
is in ``dashboard.py``. The image has FastAPI only (no polars, torch or data code), so a request
cannot download weather or run a model.

    uv run modal serve -m forecast_correction.modal_web               # temporary dev URL, reloads on edits
    uv run modal deploy -m forecast_correction.modal_web              # the persistent URL
    uv run modal run -m forecast_correction.modal_web::seed_example   # write the #14 example (station 98230)

``seed_example`` writes the station list (all stations with coordinates, from the raw Volume) and the example
under ``station:98230``; it overwrites both, so don't run it once #13 fills the cache.
"""

import modal

from forecast_correction.config import DICT_NAME
from forecast_correction.dashboard import EXAMPLE, create_app

app = modal.App("forecast-correction-web")
dashboard = modal.Dict.from_name(DICT_NAME, create_if_missing=True)
web_deps = modal.Image.debian_slim(python_version="3.14").uv_pip_install("fastapi[standard]")
image = web_deps.add_local_python_source("forecast_correction")


@app.function(image=image)
@modal.concurrent(max_inputs=100)
@modal.asgi_app()
def web():
    return create_app(dashboard)


# the web image plus polars: every container of the app imports this module, and so FastAPI
@app.function(image=web_deps.uv_pip_install("polars").add_local_python_source("forecast_correction"),
              volumes={"/raw": modal.Volume.from_name("forecast-correction-raw")})
def station_list() -> list[dict]:
    """Every station as the cache's ``"stations"`` entry, read from the raw Volume (never committed)."""
    import polars as pl

    s = pl.read_parquet("/raw/raw/smhi/stations.parquet").sort("name")
    return s.select(pl.col("station_id").cast(pl.String), "name", "lat", "lon").to_dicts()


@app.local_entrypoint()
def seed_example() -> None:
    stations = station_list.remote()
    dashboard.put("stations", stations)
    dashboard.put(f"station:{EXAMPLE['station_id']}", EXAMPLE)
    print(f"seeded {len(stations)} stations and the example for station {EXAMPLE['station_id']} into {DICT_NAME}")
