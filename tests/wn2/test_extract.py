"""Latent extraction (#17 step 2) on CPU against the fake stores: the template target time, frames read once,
latents equal to a direct run, the WB2 → ARCO switch, and the monthly files (atomic, skipped when done)."""

import json
from datetime import timedelta

from . import fakes
import numpy as np
import pytest

from forecast_correction.wn2 import era5, extract, grid

SNAPS = fakes.SAMPLE_TIMES  # 06 18Z, 07 00Z, 07 06Z: inputs 06 12Z … 07 06Z are in the ARCO fake
LONG_AGO = fakes.T0 - timedelta(days=365)  # WB2 "ended" before every snapshot: all from ARCO


def test_template_time_is_not_read_and_changes_nothing(stores, mini, target_only, monkeypatch):
    calls = []
    real = era5._fetch
    monkeypatch.setattr(era5, "_fetch", lambda ds, v, t: calls.append(t) or real(ds, v, t))
    full = era5.Reader(stores["arco"]).snapshot(fakes.SAMPLE_TIMES, target_only)
    calls.clear()
    tmpl = era5.Reader(stores["arco"]).snapshot(fakes.SAMPLE_TIMES, target_only, n_template=1)
    assert fakes.naive(fakes.SAMPLE_TIMES[2]) not in calls  # the +6 h frame is never fetched
    for v in era5.LEVEL_VARS + era5.SURFACE_VARS:
        np.testing.assert_array_equal(tmpl[v].isel(time=slice(0, 2)).values, full[v].isel(time=slice(0, 2)).values)
        assert np.isnan(tmpl[v].isel(time=2).values).all()
    a, b = mini.run(*mini.split_batch(full)), mini.run(*mini.split_batch(tmpl))
    np.testing.assert_array_equal(a.latents, b.latents)  # the model never looks at the target's data


def test_forget_drops_older_fields(stores):
    r = era5.Reader(stores["arco"])
    r.fields(fakes.SAMPLE_TIMES, ("2m_temperature",))
    r.forget(fakes.SAMPLE_TIMES[1])
    assert {t for _, t in r._cache} == set(fakes.SAMPLE_TIMES[1:])


@pytest.fixture(scope="module")
def extracted(stores, mini, target_only):
    readers = {"arco": era5.Reader(stores["arco"])}
    calls = []
    real = era5._fetch
    era5._fetch = lambda ds, v, t: calls.append((v, t)) or real(ds, v, t)
    try:
        res = extract.extract_snapshots(SNAPS, fakes.STATIONS, mini, readers, wb2_end=LONG_AGO)
    finally:
        era5._fetch = real
    return res, calls


def test_each_frame_read_once_and_the_future_never(extracted):
    _, calls = extracted
    per_time = len(era5.LEVEL_VARS + era5.SURFACE_VARS)
    inputs = [c for c in calls if c[0] not in era5.STATIC_VARS]
    assert len(inputs) == len(set(inputs)) == 4 * per_time  # 06 12Z, 06 18Z, 07 00Z, 07 06Z, each once
    assert max(t for _, t in calls) == fakes.naive(SNAPS[-1])  # nothing after the last snapshot (07 12Z isn't in the store)


def test_latents_equal_a_direct_run(extracted, stores, mini, target_only):
    res, _ = extracted
    assert res["station_latents"].shape == (3, len(fakes.STATIONS), 512) and res["station_latents"].dtype == np.float16
    assert res["source"].tolist() == ["arco"] * 3
    np.testing.assert_array_equal(res["times"], np.array([fakes.naive(s) for s in SNAPS]))
    s = SNAPS[1]
    direct = mini.run(*mini.split_batch(era5.Reader(stores["arco"]).snapshot([s - extract.STEP, s, s + extract.STEP], target_only)))
    np.testing.assert_array_equal(res["region_latents"][1], direct.latents[res["region_node_index"]].astype(np.float16))
    np.testing.assert_array_equal(res["station_latents"][1],
                                  grid.combine(direct.latents, res["node_index"], res["node_weight"]).astype(np.float16))
    # the region holds every station node, so station latents can be rebuilt from it
    pos = {n: i for i, n in enumerate(res["region_node_index"])}
    rebuilt = np.einsum("nk,tnkd->tnd", res["node_weight"],
                        res["region_latents"].astype(np.float32)[:, [[pos[n] for n in row] for row in res["node_index"]]])
    np.testing.assert_allclose(rebuilt, res["station_latents"].astype(np.float32), rtol=2e-3, atol=2e-3)


def test_source_switch(stores, mini):
    readers = {"wb2": era5.Reader(stores["wb2"]), "arco": era5.Reader(stores["arco"])}
    res = extract.extract_snapshots(SNAPS[1:], fakes.STATIONS, mini, readers, wb2_end=SNAPS[1])
    assert res["source"].tolist() == ["wb2", "arco"]
    assert np.isfinite(res["station_latents"].astype(np.float32)).all()


def test_month_files_atomic_skipped_and_forced(stores, mini, tmp_path):
    kw = dict(stores={"arco": stores["arco"], "wb2": stores["wb2"]}, wb2_end=LONG_AGO, span=(SNAPS[0], SNAPS[-1]),
              meta={"git_commit": "test"})
    first = extract.extract_month("2024-10", fakes.STATIONS, tmp_path, mini, **kw)
    assert not first["skipped"] and first["snapshots"] == 3 and first["sources"] == {"arco": 3}
    assert first["git_commit"] == "test" and first["format"] == extract.FORMAT
    assert sorted(p.name for p in tmp_path.iterdir()) == ["2024-10.json", "2024-10.npz"]  # no temp files left
    assert json.loads((tmp_path / "2024-10.json").read_text())["snapshots"] == 3
    mtime = (tmp_path / "2024-10.npz").stat().st_mtime_ns
    again = extract.extract_month("2024-10", fakes.STATIONS, tmp_path, mini, **kw)
    assert again["skipped"] and (tmp_path / "2024-10.npz").stat().st_mtime_ns == mtime
    forced = extract.extract_month("2024-10", fakes.STATIONS, tmp_path, mini, force=True, **kw)
    assert not forced["skipped"]
    z = extract.load(tmp_path)
    assert z["station_latents"].shape == (3, 3, 512)
    np.testing.assert_array_equal(z["times"], np.array([fakes.naive(s) for s in SNAPS]))
    # a file that overlaps in time is refused
    (tmp_path / "2024-11.npz").write_bytes((tmp_path / "2024-10.npz").read_bytes())
    with pytest.raises(ValueError, match="strictly increasing"):
        extract.load(tmp_path)
