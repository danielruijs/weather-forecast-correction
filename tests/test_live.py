"""The hourly issue (#13): eligible stations, write-once archive, observations attached separately, and
cache entries the dashboard serves."""

import json
import math
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
from fastapi.testclient import TestClient

from forecast_correction import live
from forecast_correction.dashboard import create_app
from forecast_correction.features.builder import Features
from forecast_correction.models.baselines import RawMEPS
from forecast_correction.models.predictions import OUTPUTS

from conftest import make_fake_features


def hour(f: Features, t: datetime) -> Features:
    keep = (f.table["issue_time"] == t).to_numpy()
    return Features(f.table.filter(pl.Series(keep)), f.seq[keep])


def bundle() -> live.Bundle:
    # a zero-error predictor; +24 h precipitation without a finite half-width
    q = pl.DataFrame([{"model": "raw", "variable": v, "horizon_h": h, "q": math.inf if (v, h) == ("precip", 24) else 1.0} for v, h in OUTPUTS])
    return live.Bundle(RawMEPS(), "raw", "v-test", None, q.with_columns(pl.col("horizon_h").cast(pl.Int8)))


def test_newest_published_bundle_without_stations(tmp_path):
    models = tmp_path / "models"
    RawMEPS().save(models / "raw" / "v2" / "model")
    record = {"model": "raw", "version": "v2", "weights": "/data/models/raw/v2/model",  # path in the training container
              "intervals": [{"model": "raw", "variable": v, "horizon_h": h, "n": 10, "q": 1.0} for v, h in OUTPUTS]}
    for comparison in ("20261201T000000Z", "20261206T000000Z"):
        (models / "comparison" / comparison).mkdir(parents=True)
        (models / "comparison" / comparison / "published_model.json").write_text(json.dumps(record))
    newest = live.newest_published(models)
    assert newest.parent.name == "20261206T000000Z"
    b = live.load_bundle(newest, models)  # an older record has no "stations": every station
    assert (b.name, b.version, b.stations, b.q.height) == ("raw", "v2", None, 8)


def test_issue_archive_verify_and_cache(tmp_path):
    f = make_fake_features(n_stations=3, days=3)
    t0 = datetime(2025, 3, 2, 12, tzinfo=UTC)
    f0 = hour(f, t0)
    f0.seq[2, :, :6] = np.nan  # station 1002 has no observation in its history: not eligible
    rows = live.issue(f0, bundle())
    assert set(rows["station_id"]) <= {1000, 1001} and rows.height > 0
    assert rows["model_version"].unique().to_list() == ["v-test"] and "run_time" in rows.columns

    # write once: replaying the hour keeps the forecast first issued
    assert live.archive(rows, tmp_path)
    first = live.issue_path(tmp_path, t0).read_bytes()
    assert not live.archive(rows.with_columns(corrected=pl.lit(99.0, pl.Float32)), tmp_path)
    assert live.issue_path(tmp_path, t0).read_bytes() == first

    # the next hour is issued; observations arrive for the +1 h targets of t0, attached without touching the forecast
    t1 = t0 + timedelta(hours=1)
    f1 = hour(f, t1)
    f1.seq[2, :, :6] = np.nan  # 1002 still silent
    live.archive(live.issue(f1, bundle()), tmp_path)
    obs = pl.DataFrame({"station_id": [1000, 1001], "time": [t1, t1], "t2m": [5.5, None], "precip": [0.3, 0.0]},
                       schema_overrides={"time": pl.Datetime("us", "UTC"), "t2m": pl.Float32, "precip": pl.Float32})
    assert live.verify(tmp_path, obs, t0, t1) == 3
    assert live.issue_path(tmp_path, t0).read_bytes() == first

    stations = pl.DataFrame({"station_id": [1000, 1001, 1002], "name": ["A", "B", "C"], "lat": [59.0, 60.0, 61.0], "lon": [18.0, 18.0, 18.0]})
    entries = live.latest_entries(stations, tmp_path)
    assert [s["station_id"] for s in entries["stations"]] == ["1000", "1001"]  # only stations with a forecast
    e = entries["station:1000"]
    assert e["issued_at"] == "2025-03-02T13:00:00Z" and e["model_version"] == "raw-v-test"
    assert [x["horizon_h"] for x in e["forecasts"]] == [1, 6, 12, 24]
    assert entries["stations"][0]["corrected_temperature_c"] == {str(x["horizon_h"]): x["temperature_c"]["corrected"] for x in e["forecasts"]}
    assert e["forecasts"][3]["precipitation_mm_h"]["interval_90"] is None  # inf half-width → no interval
    past = [x for x in e["recent_history"] if x["horizon_h"] == 1]
    assert past == [{
        "issued_at": "2025-03-02T12:00:00Z", "target_at": "2025-03-02T13:00:00Z", "horizon_h": 1,
        "temperature_c": {**past[0]["temperature_c"], "observed": 5.5},
        "precipitation_mm_h": {**past[0]["precipitation_mm_h"], "observed": 0.3},
    }]

    # scored on the verified hours: raw model, so corrected = raw for temperature
    perf = e["performance"]["by_horizon"]
    assert e["performance"]["days"] == 7 and [p["horizon_h"] for p in perf] == [1]
    t = perf[0]["temperature_c"]
    assert t["n"] == 1 and t["mae_raw"] == t["mae_corrected"]
    assert math.isclose(t["mae_raw"], abs(5.5 - past[0]["temperature_c"]["raw"]), abs_tol=0.01)
    assert [x["target_at"] for x in e["timeline"]] == ["2025-03-02T13:00:00Z"]
    everyone = entries["performance"]["by_horizon"][0]
    assert everyone["temperature_c"]["n"] == 1 and everyone["precipitation_mm_h"]["n"] == 2 and entries["performance"]["stations"] == 2

    # the dashboard serves the entries as they are
    api = TestClient(create_app(entries, now=lambda: t1)).get("/api/stations/1000").json()
    assert api == {**e, "stale": False}


def test_naive_times_are_utc(monkeypatch):
    """A replay time without a timezone means UTC, whatever the machine's local timezone."""
    import time
    from zoneinfo import ZoneInfo

    monkeypatch.setenv("TZ", "Europe/Stockholm")
    time.tzset()
    try:
        assert live.as_utc(datetime(2026, 12, 8, 22)) == datetime(2026, 12, 8, 22, tzinfo=UTC)
        assert live.as_utc(datetime(2026, 12, 8, 23, tzinfo=ZoneInfo("Europe/Stockholm"))) == datetime(2026, 12, 8, 22, tzinfo=UTC)
    finally:
        monkeypatch.delenv("TZ")
        time.tzset()
