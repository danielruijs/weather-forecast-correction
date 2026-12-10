"""The numpy-only parts of the WN2 feasibility check (#17): latent distances, the full-run estimate and the
go / no-go verdict. The parts that need JAX are tested in tests/wn2/ (separate environment)."""

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from forecast_correction.wn2 import feasibility as f


def test_latent_diff():
    a = np.array([[1.0, 0.0], [0.0, 2.0]])
    same = f.latent_diff(a, a)
    assert same["cosine_min"] == pytest.approx(1) and same["relative_diff_max"] == 0
    d = f.latent_diff(a, np.array([[0.0, 1.0], [0.0, 1.0]]))  # row 0 orthogonal, row 1 halved
    assert d["cosine_min"] == pytest.approx(0, abs=1e-12)
    assert d["relative_diff_max"] == pytest.approx(np.sqrt(2))
    assert d["relative_diff_median"] == pytest.approx((np.sqrt(2) + 0.5) / 2)


def test_n_snapshots_full_run():
    # 2016-10-31 18Z … 2026-11-22 18Z, every 6 h: 3674 days → 14,696 intervals + 1
    days = (datetime(2026, 11, 22, 18, tzinfo=UTC) - datetime(2016, 10, 31, 18, tzinfo=UTC)).days
    assert f.n_snapshots() == days * 4 + 1 == 14697
    t = datetime(2024, 1, 1, tzinfo=UTC)
    assert f.n_snapshots((t, t)) == 1 and f.n_snapshots((t, t + timedelta(hours=18))) == 4


def test_estimate():
    span = (datetime(2020, 1, 1, tzinfo=UTC), datetime(2020, 1, 2, 18, tzinfo=UTC))  # 8 snapshots
    e = f.estimate(bytes_per_time=5e8, read_s_per_time=3.0, forward_s=1.0, n_stations=142, n_region=40, width=512, span=span)
    assert e["snapshots_6h"] == 8
    assert e["era5_read_tb_all_from_0p25"] == pytest.approx(8 * 5e8 / 1e12)
    assert e["read_and_regrid_hours_one_container"] == pytest.approx(24 / 3600)
    assert e["wall_hours"] == pytest.approx(8 * 4 / 3600 / f.CONTAINERS)
    assert e["stored_gb_station_latents_f16"] == pytest.approx(8 * 142 * 512 * 2 / 1e9)
    assert "era5_read_tb_wb2_until_end" not in e
    # WB2 copy covers the first 3 snapshots (00, 06, 12 on 2020-01-01)
    e = f.estimate(bytes_per_time=5e8, read_s_per_time=3.0, forward_s=1.0, n_stations=1, n_region=1, width=1, span=span,
                   wb2_bytes_per_time=1e7, wb2_end=datetime(2020, 1, 1, 12, tzinfo=UTC))
    assert e["era5_read_tb_wb2_until_end"] == pytest.approx((3 * 1e7 + 5 * 5e8) / 1e12)
    # WB2 ends before the span: everything from the 0.25° store; ends after: everything from WB2
    before = f.estimate(bytes_per_time=5e8, read_s_per_time=1, forward_s=1, n_stations=1, n_region=1, width=1, span=span,
                        wb2_bytes_per_time=1e7, wb2_end=datetime(2019, 1, 1, tzinfo=UTC))
    after = f.estimate(bytes_per_time=5e8, read_s_per_time=1, forward_s=1, n_stations=1, n_region=1, width=1, span=span,
                       wb2_bytes_per_time=1e7, wb2_end=datetime(2030, 1, 1, tzinfo=UTC))
    assert before["era5_read_tb_wb2_until_end"] == pytest.approx(8 * 5e8 / 1e12)
    assert after["era5_read_tb_wb2_until_end"] == pytest.approx(8 * 1e7 / 1e12)


def report(backend="gpu", gpu=8e9, finite=True, deterministic=True, model=1.0, wall=5.0, hres=0.1, earlier=0.3):
    r = {"backend": backend,
         "forward": {"gpu_peak_bytes": gpu, "latents_finite": finite, "latents_deterministic": deterministic},
         "forecast_rmse_6h": {"2m_temperature": {"model": model, "persistence": 2.0},
                              "geopotential@500": {"model": 50.0, "persistence": 200.0}},
         "full_run_estimate": {"wall_hours": wall},
         "comparisons": {"era5_6h_earlier": {"station_latents": {"relative_diff_median": earlier}}}}
    if hres is not None:
        r["comparisons"]["hres_analysis"] = {"station_latents": {"relative_diff_median": hres}}
    return r


def test_verdict_go():
    v = f.verdict(report())
    assert v["go"] and all(v[k]["pass"] for k in v if k != "go")


@pytest.mark.parametrize("change, failed", [
    ({"gpu": 30e9}, "1_runs_on_24gb_gpu"),
    ({"finite": False}, "1_runs_on_24gb_gpu"),
    ({"deterministic": False}, "1_runs_on_24gb_gpu"),
    ({"model": 2.5}, "2_forecast_beats_persistence"),
    ({"model": 2.0}, "2_forecast_beats_persistence"),  # a tie is not better
    ({"wall": 30.0}, "3_full_run_within_a_day"),
])
def test_verdict_no_go(change, failed):
    v = f.verdict(report(**change))
    assert v[failed]["pass"] is False and not v["go"]


def test_verdict_live_criterion_does_not_decide_go():
    v = f.verdict(report(hres=0.5, earlier=0.3))  # HRES moves the latents more than 6 h of weather
    assert v["4_hres_closer_than_6h_of_weather"]["pass"] is False and v["go"]
    v = f.verdict(report(hres=None))  # not measured (time after 2022)
    assert v["4_hres_closer_than_6h_of_weather"]["pass"] is None and v["go"]


def test_verdict_cpu_run_cannot_pass_the_gpu_criterion():
    v = f.verdict(report(backend="cpu", gpu=None))
    assert v["1_runs_on_24gb_gpu"]["pass"] is None and not v["go"]
