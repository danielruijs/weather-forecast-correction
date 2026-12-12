"""The WN2 head (#17 step 3): which latent each row gets (point in time), the control equals the Transformer,
save/reload, and that the latents are used. Synthetic features and a synthetic latent store; CPU, seconds."""

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
import torch

from forecast_correction.features.builder import LABELS, Features
from forecast_correction.models import wn2_head
from forecast_correction.models.base import load_model
from forecast_correction.models.data import Splits, select
from forecast_correction.models.runner import fit_run
from forecast_correction.models.sequence import TransformerModel

START = datetime(2025, 3, 1, tzinfo=UTC)
DIM = 8
SMALL = {"max_epochs": 6, "d_model": 16, "heads": 2, "head_hidden": 32, "batch_size": 128, "device": "cpu", "latent_hidden": 16}
FIRST_SNAPSHOT = START + timedelta(hours=6)  # issue times before 15Z on the first day have no latent


def snapshots(first=FIRST_SNAPSHOT, last=START + timedelta(days=14)):
    out, t = [], first
    while t <= last:
        out.append(t)
        t += timedelta(hours=6)
    return out


def write_latents(path, stations, times, value=None, dim=DIM, seed=0):
    """Monthly files like extract.py's; ``value(t, station) -> (dim,)`` or random."""
    rng = np.random.default_rng(seed)
    path.mkdir(parents=True, exist_ok=True)
    lat = np.stack([[value(t, s) if value else rng.normal(size=dim) for s in stations] for t in times]).astype(np.float16)
    ns = np.array([np.datetime64(t.replace(tzinfo=None), "ns") for t in times])
    months = np.array([t.strftime("%Y-%m") for t in times])
    for m in sorted(set(months)):
        k = months == m
        np.savez(path / f"{m}.npz", times=ns[k], station_id=np.array(stations), station_latents=lat[k])
    return lat


@pytest.fixture(autouse=True)
def fresh_cache():
    wn2_head._TABLES.clear()
    yield
    wn2_head._TABLES.clear()


@pytest.fixture
def feats():
    from conftest import make_fake_features

    return make_fake_features(n_stations=3, days=12, start=START)


def test_snapshot_for_point_in_time():
    def at(h):
        t = START + timedelta(hours=h)
        s = wn2_head.snapshot_for(np.array([np.datetime64(t.replace(tzinfo=None), "ns").astype(np.int64)]), 9)[0]
        return np.datetime64(int(s), "ns")

    assert at(0) == np.datetime64("2025-02-28T12:00")  # 00Z − 9 h = 15Z the day before → 12Z
    assert at(8) == np.datetime64("2025-02-28T18:00")
    assert at(9) == np.datetime64("2025-03-01T00:00")  # exactly 9 h after 00Z
    assert at(15) == np.datetime64("2025-03-01T06:00")


def test_rows_map_to_the_right_latent_and_never_a_future_one(feats, tmp_path):
    # latent dim 0 = the snapshot's hours since START, dim 1 = station id; so every gathered value can be checked
    times = snapshots()
    write_latents(tmp_path, [999, 1000, 1001, 1002], times,
                  value=lambda t, s: np.r_[(t - START) / timedelta(hours=1), s - 1000, np.zeros(DIM - 2)])
    m = wn2_head.WN2TransformerModel(latents_dir=str(tmp_path))
    rows, coverage = m.extra.rows_and_coverage(feats)
    flat = m.extra.table.latents.reshape(-1, DIM).astype(np.float32)
    issue_h = (feats.table["issue_time"].dt.epoch("s").to_numpy() - int(START.timestamp())) / 3600
    have = rows < len(flat)
    snap_h, station = flat[rows[have], 0], flat[rows[have], 1]
    assert np.all(snap_h <= issue_h[have] - 9)  # never newer than t − 9 h …
    assert np.all(snap_h > issue_h[have] - 15)  # … and the newest such snapshot
    assert np.all(snap_h % 6 == 0)
    np.testing.assert_array_equal(station, feats.table["station_id"].to_numpy()[have] - 1000)
    # issue times before 15Z on the first day have no snapshot (the store starts 06Z): 15 hours × 3 stations
    assert (~have).sum() == 15 * 3 and coverage == pytest.approx(1 - 45 / feats.table.height)
    assert np.all(issue_h[~have] < 15)


def test_missing_latents_are_zero_with_a_flag(feats, tmp_path):
    write_latents(tmp_path, [1000, 1001, 1002], snapshots())
    m = wn2_head.WN2TransformerModel(latents_dir=str(tmp_path))
    m.extra.prepare(feats)
    rows, _ = m.extra.rows_and_coverage(feats)
    x = m.extra.batch(rows, torch.device("cpu")).numpy()
    missing = rows == m.extra.table.latents.shape[0] * 3
    assert x.shape == (len(rows), DIM + 1)
    assert np.all(x[missing] == 0) and np.all(x[~missing, -1] == 1)
    # normalised with the training rows' statistics
    assert np.abs(x[~missing, :-1].mean(0)).max() < 0.2 and np.abs(x[~missing, :-1].std(0) - 1).max() < 0.2


def test_control_is_exactly_the_transformer(feats):
    cut = int(feats.table.height * 0.7)
    train, val = Features(feats.table[:cut], feats.seq[:cut]), Features(feats.table[cut:], feats.seq[cut:])
    cfg = {k: v for k, v in SMALL.items() if k != "latent_hidden"}
    control = wn2_head.WN2TransformerModel(use_latents=False, latents_dir="/nonexistent", **SMALL)
    plain = TransformerModel(**cfg)
    control.fit(train, val)
    plain.fit(train, val)
    a, b = control.net.state_dict(), plain.net.state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    np.testing.assert_array_equal(control.predict(val), plain.predict(val))  # and never opened the latents


def latent_driven(feats, tmp_path):
    """Labels that depend on the row's latent (dim 0), which the head can see and the control cannot."""
    lat = write_latents(tmp_path, [1000, 1001, 1002], snapshots(first=START - timedelta(days=1)), seed=3)
    m = wn2_head.WN2TransformerModel(latents_dir=str(tmp_path))
    rows, coverage = m.extra.rows_and_coverage(feats)
    assert coverage == 1.0
    signal = lat.reshape(-1, DIM)[rows, 0].astype(np.float32)
    t = feats.table.with_columns((feats.table[c] + 1.5 * signal) for c in LABELS)
    wn2_head._TABLES.clear()
    return Features(t, feats.seq)


def test_fit_save_reload_and_latents_are_used(feats, tmp_path):
    f = latent_driven(feats, tmp_path / "latents")
    splits = Splits.chronological(f.table["issue_time"].min(), f.table["issue_time"].max())
    common = {**SMALL, "latents_dir": str(tmp_path / "latents"), "max_epochs": 30, "lr": 3e-3}
    head = fit_run("wn2_transformer", f, splits, common, tmp_path / "runs", "head")
    ctrl = fit_run("wn2_transformer", f, splits, {**common, "use_latents": False}, tmp_path / "runs", "ctrl")
    import json

    rh, rc = (json.loads((d / "run.json").read_text()) for d in (head, ctrl))
    assert rh["fit_info"]["n_extra_inputs"] == DIM + 1 and rc["fit_info"]["n_extra_inputs"] == 0
    assert rh["fit_info"]["latents"]["train_coverage"] == 1.0 and rh["fit_info"]["latents"]["dim"] == DIM
    # the latent-driven part of the labels is learnable only with latents (measured: 0.04 vs 0.98)
    assert rh["fit_info"]["best_val_loss"] < 0.3 * rc["fit_info"]["best_val_loss"]
    # reloaded (fresh latent cache) predicts the same
    val = select(f, splits, "val")
    model = load_model(head / "model")
    before = model.predict(val)
    wn2_head._TABLES.clear()
    np.testing.assert_array_equal(load_model(head / "model").predict(val), before)


def test_inconsistent_latent_files_are_refused(tmp_path):
    write_latents(tmp_path / "a", [1000, 1001], snapshots(last=START + timedelta(days=40)))
    bad = np.load(tmp_path / "a" / "2025-04.npz")
    np.savez(tmp_path / "a" / "2025-04.npz", times=bad["times"], station_id=np.array([1000, 1002]), station_latents=bad["station_latents"])
    with pytest.raises(ValueError, match="station_id differs"):
        wn2_head.load_station_latents(tmp_path / "a")
    write_latents(tmp_path / "b", [1000], snapshots())
    (tmp_path / "b" / "2025-02.npz").write_bytes((tmp_path / "b" / "2025-03.npz").read_bytes())  # overlapping copy
    with pytest.raises(ValueError, match="strictly increasing"):
        wn2_head.load_station_latents(tmp_path / "b")
    with pytest.raises(FileNotFoundError):
        wn2_head.load_station_latents(tmp_path / "empty")


def test_principal_components(feats, tmp_path):
    """latent_pcs = k: k whitened components fitted on the training rows, kept through save/reload."""
    write_latents(tmp_path / "l", [1000, 1001, 1002], snapshots(first=START - timedelta(days=1)), seed=5)
    m = wn2_head.WN2TransformerModel(latents_dir=str(tmp_path / "l"), latent_pcs=3, **SMALL)
    assert m.extra.width == 4
    cut = int(feats.table.height * 0.7)
    train, val = Features(feats.table[:cut], feats.seq[:cut]), Features(feats.table[cut:], feats.seq[cut:])
    info = m.fit(train, val)
    assert info["n_extra_inputs"] == 4 and info["latents"]["pcs"] == 3
    rows, _ = m.extra.rows_and_coverage(train)
    x = m.extra.batch(np.unique(rows), torch.device("cpu")).numpy()[:, :3]
    np.testing.assert_allclose(x.std(0), 1, atol=0.02)  # whitened on the training rows (float16 table)
    np.testing.assert_allclose(np.corrcoef(x.T), np.eye(3), atol=0.05)  # uncorrelated components
    m.save(tmp_path / "model")
    wn2_head._TABLES.clear()
    np.testing.assert_array_equal(load_model(tmp_path / "model").predict(val), m.predict(val))


def test_delay_under_nine_hours_is_refused(tmp_path):
    """ERA5's 12-hour assimilation windows reach s + 9 h (00Z, 12Z): a shorter delay would leak observations after t."""
    with pytest.raises(ValueError, match="after the issue time"):
        wn2_head.WN2TransformerModel(latents_dir=str(tmp_path), latent_delay_h=6)
    wn2_head.WN2TransformerModel(latents_dir=str(tmp_path), latent_delay_h=9)
    wn2_head.WN2TransformerModel(use_latents=False, latent_delay_h=0)  # the control never reads latents


def test_head_on_a_frozen_base(feats, tmp_path):
    """base_run: the encoder and head-input layer come from a trained Transformer and stay fixed (and in eval mode),
    only the latent branch and the output MLP train."""
    write_latents(tmp_path / "l", [1000, 1001, 1002], snapshots(first=START - timedelta(days=1)), seed=7)
    cut = int(feats.table.height * 0.7)
    train, val = Features(feats.table[:cut], feats.seq[:cut]), Features(feats.table[cut:], feats.seq[cut:])
    cfg = {k: v for k, v in SMALL.items() if k != "latent_hidden"}
    base = TransformerModel(**cfg)
    base.fit(train, val)
    base.save(tmp_path / "base")
    head = wn2_head.WN2TransformerModel(latents_dir=str(tmp_path / "l"), base_run=str(tmp_path / "base"), latent_pcs=4, **SMALL)
    info = head.fit(train, val)
    b, h = base.net.state_dict(), head.net.state_dict()
    for k in b:
        if k.split(".")[0] in wn2_head.FROZEN:
            assert torch.equal(b[k], h[k]), k  # copied and never updated
    assert not head.net.encoder.training and not head.net.head_in.training  # no dropout in the frozen part
    assert info["base_run"]["frozen_params"] == sum(p.numel() for n, p in base.net.named_parameters() if n.split(".")[0] in wn2_head.FROZEN)
    assert info["base_run"]["trainable_params"] == sum(p.numel() for p in head.net.parameters() if p.requires_grad) > 0
    # the saved head reloads to the same predictions without needing the base again
    head.save(tmp_path / "head")
    (tmp_path / "base" / "model.pt").unlink()
    wn2_head._TABLES.clear()
    np.testing.assert_array_equal(load_model(tmp_path / "head").predict(val), head.predict(val))


def test_frozen_base_must_match(feats, tmp_path):
    write_latents(tmp_path / "l", [1000, 1001, 1002], snapshots(first=START - timedelta(days=1)), seed=7)
    cut = int(feats.table.height * 0.7)
    train, val = Features(feats.table[:cut], feats.seq[:cut]), Features(feats.table[cut:], feats.seq[cut:])
    cfg = {k: v for k, v in SMALL.items() if k != "latent_hidden"}
    other = TransformerModel(**cfg)
    other.fit(Features(feats.table[:cut // 2], feats.seq[:cut // 2]), val)  # other training rows → other normalisation
    other.save(tmp_path / "other")
    with pytest.raises(ValueError, match="normalised its inputs differently"):
        wn2_head.WN2TransformerModel(latents_dir=str(tmp_path / "l"), base_run=str(tmp_path / "other"), **SMALL).fit(train, val)
    from forecast_correction.models.baselines import RawMEPS

    RawMEPS().save(tmp_path / "raw")
    with pytest.raises(ValueError, match="must be a Transformer run"):
        wn2_head.WN2TransformerModel(latents_dir=str(tmp_path / "l"), base_run=str(tmp_path / "raw"), **SMALL).fit(train, val)

