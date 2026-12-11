"""The dashboard serves the cache as it is, flags stale and missing forecasts, and runs nothing else."""

import subprocess
import sys
from datetime import UTC, datetime

from fastapi.testclient import TestClient

from forecast_correction.dashboard import STALE_AFTER, create_app

# a station response as the hourly predictor writes it (one horizon; production has all four)
STATION = {
    "station_id": "98230",
    "issued_at": "2026-11-24T14:00:00Z",
    "model_version": "pilot-v1",
    "forecasts": [{
        "target_at": "2026-11-24T15:00:00Z",
        "horizon_h": 1,
        "temperature_c": {"raw": 3.2, "corrected": 2.8, "interval_90": [1.6, 4.0]},
        "precipitation_mm_h": {"raw": 0.2, "corrected": 0.1, "interval_90": [0.0, 0.6]},
    }],
    "recent_history": [],
}
ISSUED = datetime.fromisoformat(STATION["issued_at"])


def client(cache: dict, now: datetime) -> TestClient:
    return TestClient(create_app(cache, now=lambda: now))


def test_dashboard():
    no_interval = {**STATION, "station_id": "1", "forecasts": [{**STATION["forecasts"][0], "temperature_c": {"raw": 3.2, "corrected": 2.8}}]}
    cache = {
        "stations": [{"station_id": "98230", "name": None, "lat": 59.35, "lon": 18.06}, {"station_id": "1", "name": "One", "lat": None, "lon": None}],
        "station:98230": STATION,
        "station:1": no_interval,
    }
    fresh = client(cache, ISSUED + STALE_AFTER)
    stale = client(cache, ISSUED + STALE_AFTER + STALE_AFTER)

    assert "<select" in fresh.get("/").text
    assert fresh.get("/api/stations").json() == cache["stations"]
    assert fresh.get("/api/stations/98230").json() == {**STATION, "stale": False}
    assert stale.get("/api/stations/98230").json()["stale"] is True
    assert fresh.get("/api/stations/1").json()["forecasts"][0]["temperature_c"] == {"raw": 3.2, "corrected": 2.8}
    assert fresh.get("/api/stations/2").status_code == 404
    assert client({}, ISSUED).get("/api/stations").json() == []
    assert client({"performance": {"days": 7, "by_horizon": []}}, ISSUED).get("/api/performance").json() == {"days": 7, "by_horizon": []}
    assert client({}, ISSUED).get("/api/performance").json() is None



def test_dashboard_loads_no_data_or_model_code():
    """The web image has FastAPI only; the app must not need the data download or model code (this process
    already imported them through conftest, so check in a fresh one)."""
    code = (
        "import sys; from forecast_correction.dashboard import create_app; create_app({}); "
        "print(sorted(m for m in sys.modules if m.startswith(('forecast_correction.data', 'forecast_correction.models', 'polars', 'torch'))))"
    )
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "[]"
