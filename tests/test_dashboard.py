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


def test_wn2_endpoints():
    """The WN2 extension's evaluation is served as cached; absent → null / 404, so the page hides the section."""
    wn2 = {"about": "offline", "splits": {"val": "v", "test": "t"}, "head": "wn2_pca16_s0", "head_label": "WN2 head",
           "models": [{"key": "transformer", "label": "T", "val_score": 0.2468, "test_score": 0.2451, "shown": True}],
           "effect": {}, "test_by_horizon": [], "stations": 142, "generated_at": "2026-12-11T00:00:00Z"}
    st = {"station_id": "98230", "test_by_horizon": [{"horizon_h": 1, "temperature_c": {"n": 10, "raw": 1.2, "transformer": 0.6, "wn2": 0.59},
                                                      "precipitation_mm_h": None}]}
    c = client({"wn2": wn2, "wn2:station:98230": st, "station:98230": STATION}, ISSUED)
    assert c.get("/api/wn2").json() == wn2
    assert c.get("/api/wn2/stations/98230").json() == st
    assert c.get("/api/wn2/stations/1").status_code == 404
    assert c.get("/api/stations/98230").json()["station_id"] == "98230"  # the live entry is untouched
    assert client({}, ISSUED).get("/api/wn2").json() is None
    page = c.get("/").text
    assert "wn2Section" in page and "api/wn2" in page



def test_dashboard_loads_no_data_or_model_code():
    """The web image has FastAPI only; the app must not need the data download or model code (this process
    already imported them through conftest, so check in a fresh one)."""
    code = (
        "import sys; from forecast_correction.dashboard import create_app; create_app({}); "
        "print(sorted(m for m in sys.modules if m.startswith(('forecast_correction.data', 'forecast_correction.models', 'polars', 'torch'))))"
    )
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "[]"
