"""The whole feasibility run (#17) end to end on CPU: fake stores, the real Mini weights, three stations."""

import json
from pathlib import Path
from datetime import UTC, datetime, timedelta

from . import fakes
import numpy as np
import pytest

from forecast_correction.wn2 import feasibility, model

FAR = datetime(2100, 1, 1, tzinfo=UTC)


@pytest.fixture(scope="module")
def run(mini, stores, tmp_path_factory):
    out = tmp_path_factory.mktemp("feasibility")
    counter = iter(range(0, 10**12, 10**6))  # fake network counter: +1 MB per call
    s = feasibility.Stores(era5=stores["arco"], wb2=stores["wb2"], hres=stores["hres"], wb2_end=FAR, hres_end=FAR)
    report = feasibility.run(fakes.ISSUE, fakes.STATIONS, out, stores=s, mini=mini, net_bytes=lambda: next(counter))
    return report, out


def test_report_written_and_complete(run):
    report, out = run
    assert json.loads((out / "report.json").read_text()) == json.loads(json.dumps(report))
    assert set(report) >= {"issue", "model", "era5", "forward", "forecast_rmse_6h", "stations", "comparisons",
                           "full_run_estimate", "verdict"}
    assert report["issue"] == fakes.ISSUE.isoformat()
    assert report["era5"]["regridded"] is True and report["era5"]["times"][1] == fakes.ISSUE.isoformat()
    assert report["forward"]["latent_shape"] == [10242, 512]
    assert report["forward"]["latents_deterministic"] and report["forward"]["latents_finite"]
    assert report["forward"]["latents_run_to_run"]["relative_diff_max"] == 0  # CPU: bit for bit
    assert report["model"]["mesh_nodes"] == 10242 and report["model"]["attention"] == "triblockdiag_mha"


def test_latents_file(run):
    report, out = run
    z = np.load(out / "latents.npz")
    n, k = len(fakes.STATIONS), feasibility.K_NODES
    assert z["station_id"].tolist() == [s["station_id"] for s in fakes.STATIONS]
    assert z["node_index"].shape == (n, k) and np.allclose(z["node_weight"].sum(1), 1)
    for key in ("station_latents", "station_latents_wb2", "station_latents_hres"):
        assert z[key].shape == (n, 512) and z[key].dtype == np.float16 and np.isfinite(z[key]).all(), key
    nodes = len(z["region_node_index"])
    assert nodes == report["stations"]["region_nodes"] > 10  # Sweden box at ~2° spacing
    assert z["region_latents"].shape == (nodes, 512)
    assert ((z["region_node_lat"] >= 53) & (z["region_node_lat"] <= 71)).all()
    assert report["stations"]["nearest_node_km"]["max"] < 200


def test_forecast_and_comparisons(run):
    report, _ = run
    for name, c in report["forecast_rmse_6h"].items():
        assert c["model"] < c["persistence"], name
    comp = report["comparisons"]
    assert set(comp) == {"era5_6h_earlier", "wb2_1deg", "hres_analysis"}
    # the fake's "6 h earlier" repeats a sample time, so it is a real but small change
    assert 0 < comp["era5_6h_earlier"]["station_latents"]["relative_diff_median"]
    # WB2 fake = the sample exactly, our store = the sample up- and down-sampled: smooth fields agree closely,
    # rough ones (vertical velocity, humidity, 10 m wind) lose detail in the fake's round trip but stay related
    fields = comp["wb2_1deg"]["fields_rmse_over_std"]
    for v in ("temperature", "geopotential", "mean_sea_level_pressure", "2m_temperature", "sea_surface_temperature"):
        assert fields[v] < 0.05, v
    assert max(fields.values()) < 0.8
    assert comp["wb2_1deg"]["station_latents"]["cosine_min"] > 0.9
    hres = comp["hres_analysis"]
    assert set(hres["from_era5"]) == {"sea_surface_temperature", "geopotential_at_surface", "land_sea_mask"}
    assert hres["sst_lag_days"] == 6
    assert 0 < hres["fields_rmse_over_std"]["2m_temperature"] < 0.1  # the 0.25 K offset
    assert hres["fields_rmse_over_std"]["geopotential"] < 1e-6  # unchanged in the fake (float32 rounding only)
    # a 0.25 K warmer analysis barely moves the forecast or the latents: well within 6 h of weather
    for name, c in hres["forecast_rmse_6h"].items():
        assert c["model"] < c["persistence"], name
    assert hres["station_latents"]["relative_diff_median"] < comp["era5_6h_earlier"]["station_latents"]["relative_diff_median"]


def test_estimate_and_verdict(run):
    report, _ = run
    e = report["full_run_estimate"]
    assert e["snapshots_6h"] == feasibility.n_snapshots()
    assert e["era5_read_tb_all_from_0p25"] > 0 and e["forward_hours_one_container"] > 0
    assert e["stored_gb_station_latents_f16"] == pytest.approx(e["snapshots_6h"] * 3 * 512 * 2 / 1e9)
    v = report["verdict"]
    assert v["2_forecast_beats_persistence"]["pass"] is True
    assert v["1_runs_on_24gb_gpu"]["pass"] is None and v["go"] is False  # a CPU run cannot decide the GPU criterion
    assert v["4_hres_closer_than_6h_of_weather"]["pass"] is True


def test_comparisons_skipped_after_the_stores_end(mini, stores, tmp_path):
    s = feasibility.Stores(era5=stores["arco"], wb2=stores["wb2"], hres=stores["hres"],
                           wb2_end=fakes.T0, hres_end=fakes.T0)  # both end before t + 6 h
    report = feasibility.run(fakes.ISSUE, fakes.STATIONS[:1], tmp_path, stores=s, mini=mini, net_bytes=lambda: 0)
    assert set(report["comparisons"]) == {"era5_6h_earlier"}
    assert "era5_read_tb_wb2_until_end" not in report["full_run_estimate"]
    assert report["verdict"]["4_hres_closer_than_6h_of_weather"]["pass"] is None


@pytest.mark.parametrize("issue", [fakes.ISSUE + timedelta(hours=3), fakes.ISSUE + timedelta(minutes=30)])
def test_issue_must_be_synoptic(issue, tmp_path):
    with pytest.raises(ValueError, match="synoptic"):
        feasibility.run(issue, fakes.STATIONS, tmp_path, mini=object())


def test_weights_cache(tmp_path, monkeypatch):
    """A cached checkpoint is read from disk, not downloaded again."""
    cached = tmp_path / "WeatherNextCyclones_Mini_2023.npz"
    cached.write_bytes((fakes.CACHE / "WeatherNextCyclones_Mini_2023.npz").read_bytes())
    monkeypatch.setattr(model.urllib.request, "urlopen", lambda *a, **k: pytest.fail("downloaded despite the cache"))
    size, params = model.Mini._load_params("2023", tmp_path)
    assert size == cached.stat().st_size and params


def test_downloaded_weights_are_cached_atomically(tmp_path, monkeypatch):
    """The download is written through a temporary file: the cache never holds a partial checkpoint."""
    import io

    blob = (fakes.CACHE / "WeatherNextCyclones_Mini_2023.npz").read_bytes()
    monkeypatch.setattr(model.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(blob))
    import forecast_correction.wn2 as wn2

    replaced = []
    real = wn2.os.replace
    monkeypatch.setattr(wn2.os, "replace", lambda a, b: replaced.append((Path(a).name, Path(b).name)) or real(a, b))
    size, params = model.Mini._load_params("2023", tmp_path)
    assert size == len(blob) and params
    assert replaced and replaced[0][1] == "WeatherNextCyclones_Mini_2023.npz" and replaced[0][0].endswith(".tmp")
    assert sorted(f.name for f in tmp_path.iterdir()) == ["WeatherNextCyclones_Mini_2023.npz"]  # no temp file left

