"""Modal app for the station forecast dashboard (#14): FastAPI over the dashboard cache.

Separate from the hourly data app (``modal_app.py``), so deploying the dashboard never redeploys its
schedule. The page only reads the Modal Dict that the hourly predictor (#13) fills; the cache contract
is in ``dashboard.py``. The image has FastAPI only (no polars, torch or data code), so a request
cannot download weather or run a model.

    uv run modal serve -m forecast_correction.modal_web    # temporary dev URL, reloads on edits
    uv run modal deploy -m forecast_correction.modal_web   # the persistent URL
"""

import modal

from forecast_correction.config import DICT_NAME
from forecast_correction.dashboard import create_app

app = modal.App("forecast-correction-web")
dashboard = modal.Dict.from_name(DICT_NAME, create_if_missing=True)
web_deps = modal.Image.debian_slim(python_version="3.14").uv_pip_install("fastapi[standard]")
image = web_deps.add_local_python_source("forecast_correction")


@app.function(image=image)
@modal.concurrent(max_inputs=100)
@modal.asgi_app()
def web():
    return create_app(dashboard)
