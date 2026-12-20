"""Fit, save, reload and evaluate one model on the chronological splits, and the model comparison
(#12): ``compare_runs`` freezes the validation winner, ``refit_winner`` refits it on train +
validation, ``calibrate_run`` fits its 90 % intervals on the calibration year and writes
``published_model.json`` next to ``model_selection.json``: the one record of the published model.

A run directory ``data/models/{model}/{run_id}/`` holds::

    model/                       the saved model (reloadable with ``load_model``)
    run.json                     config, splits, data description, fit facts, runtime/memory, metrics
    predictions_{split}.parquet  common prediction rows (see predictions.py)
    metrics_{split}.parquet      metrics per variable x horizon
    interval_widths.parquet      calibrated runs: conformal half-width q per output (added to every later prediction)
"""

from __future__ import annotations

import calendar
import json
import logging
import os
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from forecast_correction.config import MODELS_DIR, git_commit
from forecast_correction.features.builder import LABELS, Features, mask_labels_after
from forecast_correction.models.base import (
    load_model,
    machine,
    make_model,
    measure,
    model_class,
)
from forecast_correction.models.data import FEATURES_DIR, H, Splits, describe, load_features, month_stems, select, subset
from forecast_correction.models.predictions import (
    COVERAGE,
    add_intervals,
    fit_intervals,
    metrics,
    rank_models,
    summary_table,
    to_predictions,
)

log = logging.getLogger(__name__)
COMPARISONS_DIR = MODELS_DIR / "comparison"


def same_stations(a: list[int] | None, b: list[int] | None) -> bool:
    """Whether two ``--stations`` selections load the same stations: order does not matter, and None
    (all stations) only equals None."""
    return (None if a is None else sorted(a)) == (None if b is None else sorted(b))


def check_stations(record: dict[str, Any], data_args: dict[str, Any] | None) -> None:
    """Refuse to use a run on other stations than it was fit on (when ``data_args`` says which)."""
    if data_args is None:
        return
    fit_on = record["data"]["args"].get("stations")
    if not same_stations(fit_on, data_args.get("stations")):
        raise ValueError(f"the run was fit on stations {fit_on or 'all'}, not {data_args.get('stations') or 'all'}")


HISTORY_DAYS = 31  # rolling bias: 30-day window + the +24 h horizon


def history_before(features: Features, splits: Splits, split: str) -> Features:
    """The ``HISTORY_DAYS`` of rows just before ``split`` starts, labels unmasked: outcomes a live
    system would know by then, or learn during the split. Each model's own rules decide which of
    them it may use at each issue time."""
    lo, _ = splits.bounds(split)
    t = features.table["issue_time"]
    if lo is None:
        return subset(features, np.zeros(len(t), bool))
    return subset(features, ((t < lo) & (t >= lo - timedelta(days=HISTORY_DAYS))).to_numpy())


def evaluate(model, f: Features, name: str, run_dir: Path, split: str, history: Features | None = None) -> dict[str, Any]:
    """Predict ``f``, write the prediction rows and metrics for ``split``; returns timings and
    metric rows. Timings: the whole split, per sample, and one live hour (all stations at the
    split's last issue time, what the hourly predictor does)."""
    if history is not None:
        if not history.table.height and hasattr(model, "with_history"):
            log.warning("no rows before %s were loaded: %s starts without history (load the month before)", split, name)
        model.set_history(history)
    with measure() as m:
        pred = model.predict(f)
    last = (f.table["issue_time"] == f.table["issue_time"].max()).to_numpy()
    with measure() as live:
        model.predict(subset(f, last))
    timing = {
        **m,
        "samples": f.table.height,
        "ms_per_sample": round(1000 * m["seconds"] / max(f.table.height, 1), 4),
        "live_hour_seconds": live["seconds"],
        "live_hour_samples": int(last.sum()),
    }
    rows = to_predictions(f, pred, name)
    if (run_dir / "interval_widths.parquet").exists():
        rows = add_intervals(rows, pl.read_parquet(run_dir / "interval_widths.parquet"))
    rows.write_parquet(run_dir / f"predictions_{split}.parquet")
    met = metrics(rows)
    met.write_parquet(run_dir / f"metrics_{split}.parquet")
    log.info(
        "%s on %s: %d samples in %.2f s (%.3f ms/sample; one live hour of %d stations %.2f s)\n%s",
        name, split, f.table.height, m["seconds"], timing["ms_per_sample"], timing["live_hour_samples"],
        live["seconds"], summary_table(met),
    )
    return {"predict": timing, "metrics": met.to_dicts()}


def fit_run(
    model_name: str,
    features: Features,
    splits: Splits,
    params: dict[str, Any] | None = None,
    out_root: Path = MODELS_DIR,
    run_id: str | None = None,
    data_args: dict[str, Any] | None = None,
) -> Path:
    """Fit on train (tuning/early stopping on val), save, **reload**, and evaluate the reloaded model
    on the validation split. Returns the run directory."""
    train = select(features, splits, "train")
    val = select(features, splits, "val")
    if not train.table.height:
        raise ValueError(f"empty training split for {splits}")
    run_id = run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = out_root / model_name / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    model = make_model(model_name, **(params or {}))
    log.info("fitting %s on %d rows (val %d) → %s", model_name, train.table.height, val.table.height, run_dir)
    with measure() as fit_m:
        info = model.fit(train, val if val.table.height else None)
    model.save(run_dir / "model")
    reloaded = load_model(run_dir / "model")

    train_rows = train.table.height
    fit_m |= {"train_samples": train_rows, "ms_per_train_sample": round(1000 * fit_m["seconds"] / train_rows, 4)}
    record: dict[str, Any] = {
        "model": model_name,
        "run_id": run_id,
        "created": datetime.now(UTC).isoformat(),
        "git_commit": git_commit(),
        "labels": list(LABELS),
        "config": json.loads((run_dir / "model" / "model.json").read_text())["config"],
        "splits": splits.to_json(),
        "data": {"args": data_args or {}, "train": describe(train), "val": describe(val)},
        "fit": fit_m,
        "fit_info": info,
        "machine": machine(),
    }
    if val.table.height:
        # scored on every known outcome; the history is the 31 days before validation
        val_all = select(features, splits, "val", mask_labels=False)
        record["val"] = evaluate(reloaded, val_all, model_name, run_dir, "val", history_before(features, splits, "val"))
    (run_dir / "run.json").write_text(json.dumps(record, indent=2, default=str))
    return run_dir


def predict_run(
    run_dir: Path, features: Features, split: str, splits: Splits | None = None, data_args: dict[str, Any] | None = None
) -> pl.DataFrame:
    """Predict ``split`` with a saved run (its own splits unless given) and store the rows/metrics.
    With ``data_args``, refuses stations other than the run was fit on."""
    record = json.loads((run_dir / "run.json").read_text())
    check_stations(record, data_args)
    splits = splits or Splits.from_json(record["splits"])
    f = select(features, splits, split, mask_labels=False)  # evaluation may use every known outcome
    if not f.table.height:
        lo, hi = splits.bounds(split)
        raise ValueError(f"no rows for split {split!r} ({lo} … {hi}) in the loaded data; load the months it covers")
    model = load_model(run_dir / "model")
    result = evaluate(model, f, record["model"], run_dir, split, history_before(features, splits, split))
    record.setdefault("evaluations", {})[split] = result | {"data": describe(f), "splits": splits.to_json()}
    (run_dir / "run.json").write_text(json.dumps(record, indent=2, default=str))
    return pl.read_parquet(run_dir / f"metrics_{split}.parquet")


# --- model comparison (#12) -------------------------------------------------------------------


def _record(run_dir: Path) -> dict[str, Any]:
    return json.loads((run_dir / "run.json").read_text())


def compare_runs(run_dirs: list[Path], out_root: Path = COMPARISONS_DIR, comparison_id: str | None = None) -> Path:
    """Rank the candidate runs on their validation predictions (``rank_models``) and freeze the
    choice in ``{out_root}/{id}/model_selection.json``. One run per model, all on the same splits.
    Returns the path of ``model_selection.json``."""
    records = {d: _record(d) for d in run_dirs}
    names = [r["model"] for r in records.values()]
    if len(set(names)) != len(names):
        raise ValueError(f"one run per model, got {sorted(names)}")
    if len({json.dumps(r["splits"], sort_keys=True) for r in records.values()}) != 1:
        raise ValueError("the runs use different splits; fit every candidate on the same ones")
    first = next(iter(records.values()))["data"]["args"].get("stations")
    if not all(same_stations(first, r["data"]["args"].get("stations")) for r in records.values()):
        raise ValueError("the runs use different stations; fit every candidate on the same ones")
    missing = [str(d) for d in run_dirs if not (d / "predictions_val.parquet").exists()]
    if missing:
        raise ValueError(f"no validation predictions in {missing}")
    # models=: a candidate whose predictions file has no rows must fail, not drop out of the ranking
    ranking = rank_models(pl.concat([pl.read_parquet(d / "predictions_val.parquet") for d in run_dirs]), models=names)
    out = out_root / (comparison_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"))
    out.mkdir(parents=True, exist_ok=False)
    selection = {
        "created": datetime.now(UTC).isoformat(),
        "git_commit": git_commit(),
        "rule": "rank_models: mean RMSE skill over the 8 outputs on validation hours every model predicts",
        "splits": next(iter(records.values()))["splits"],
        # absolute, not resolve(): resolve follows the Modal volume mount to an internal path
        "candidates": {r["model"]: str(d.absolute()) for d, r in records.items()},
        "ranking": ranking.to_dicts(),
        "winner": ranking["model"][0],
    }
    path = out / "model_selection.json"
    path.write_text(json.dumps(selection, indent=2, default=str))
    with pl.Config(tbl_rows=20, float_precision=4, tbl_hide_dataframe_shape=True):
        log.info("validation ranking (winner %s):\n%s", selection["winner"], ranking)
    return path


def refit_winner(selection: Path, features: Features, out_root: Path = MODELS_DIR, data_args: dict[str, Any] | None = None) -> Path:
    """Refit the frozen winner on train + validation with its own config and what it chose on
    validation (``refit_config``). Returns the new run directory."""
    sel = json.loads(selection.read_text())
    winner = sel["winner"]
    splits = Splits.from_json(sel["splits"])
    data_args = {**(data_args or {}), "splits": "selection", "selection": str(selection.absolute())}
    params: dict[str, Any] = {}
    start = splits.start
    # raw MEPS may win without being a candidate run; then the candidates (all on the same splits and
    # stations, checked by compare_runs) say which stations and first training hour the comparison used
    ref = sel["candidates"].get(winner) or next(iter(sel["candidates"].values()), None)
    if ref is not None:
        rec = _record(Path(ref))
        check_stations(rec, data_args)
        # plan splits have no start: the first training hour is where train begins
        start = start or datetime.fromisoformat(rec["data"]["train"]["first_issue_time"])
        if winner in sel["candidates"]:
            params = rec["config"] | model_class(winner).refit_config(rec["fit_info"])
    t = features.table["issue_time"]
    if t.max() < splits.val_end - H or (start is not None and t.min() > start):
        raise ValueError(f"loaded data ({t.min()} … {t.max()}) do not cover train + validation; load all their months")
    # train + validation from the winner's own first training hour (not whatever earlier months were
    # loaded); empty validation split
    refit_splits = replace(splits, start=start, train_end=splits.val_end)
    return fit_run(winner, features, refit_splits, params, out_root, data_args=data_args)


def _apply_intervals(run_dir: Path, q: pl.DataFrame) -> None:
    """Put the intervals ``q`` on every stored prediction of the run (replacing older bounds) and
    recompute its metrics, so no file or ``run.json`` entry keeps intervals from an earlier ``q``."""
    record = _record(run_dir)
    for path in sorted(run_dir.glob("predictions_*.parquet")):
        split = path.stem.removeprefix("predictions_")
        rows = add_intervals(pl.read_parquet(path).drop("lower", "upper", strict=False), q)
        rows.write_parquet(path)
        met = metrics(rows)
        met.write_parquet(run_dir / f"metrics_{split}.parquet")
        if split in record.get("evaluations", {}):
            record["evaluations"][split]["metrics"] = met.to_dicts()
        if split == "val" and "val" in record:  # fit_run's own validation evaluation
            record["val"]["metrics"] = met.to_dicts()
    (run_dir / "run.json").write_text(json.dumps(record, indent=2, default=str))


def calibrate_run(
    run_dir: Path, features: Features, coverage: float = COVERAGE, data_args: dict[str, Any] | None = None, out: Path | None = None
) -> Path:
    """Predict the calibration split, fit the conformal half-widths (``interval_widths.parquet``, added to
    every later prediction of this run, and put on every earlier one, the calibration rows included)
    and write ``published_model.json``: where the weights are, how to load and call the model, its
    training cutoff, stations and intervals. It goes next to the run's ``model_selection.json`` (into
    the run directory only for runs not refit from a selection). Returns its path. With ``data_args``,
    refuses stations other than the run was fit on. ``out``: write the record there instead. Safe to run again: the old intervals are removed
    before the calibration split is predicted."""
    check_stations(_record(run_dir), data_args)
    # predictions_cal must not use an old q; it is moved aside (not deleted) so a failed calibration
    # leaves the run as it was
    widths, old = run_dir / "interval_widths.parquet", run_dir / "interval_widths.previous.parquet"
    if widths.exists():
        widths.replace(old)
    try:
        predict_run(run_dir, features, "cal")
    except BaseException:
        if old.exists():
            old.replace(widths)
        raise
    old.unlink(missing_ok=True)
    q = fit_intervals(pl.read_parquet(run_dir / "predictions_cal.parquet"), coverage)
    q.write_parquet(run_dir / "interval_widths.parquet")
    _apply_intervals(run_dir, q)
    record = _record(run_dir)
    model = load_model(run_dir / "model")
    selection = record["data"]["args"].get("selection")
    published = {
        "model": record["model"],  # load_model(weights) picks the class from model/model.json
        "version": record["run_id"],
        "volume": os.environ.get("FC_DATA_VOLUME"),  # Modal Volume holding the run (None for local runs)
        "weights": str((run_dir / "model").absolute()),  # load with load_model(Path(weights))
        "git_commit": record["git_commit"],
        "training_cutoff": record["data"]["train"]["last_issue_time"],  # last issue hour actually trained on
        "labels": record["labels"],
        "stations": record["data"]["args"].get("stations"),  # None: every station in the feature files
        "feature_order": getattr(model, "columns", None) or getattr(model, "head_cols", None),
        "coverage": coverage,
        "intervals": q.to_dicts(),
        "calibration": record["evaluations"]["cal"]["data"],
    }
    path = out or (Path(selection).parent if selection else run_dir) / "published_model.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(published, indent=2, default=str))
    log.info("intervals (coverage %.2f):\n%s", coverage, q)
    return path


# --- yearly updates (#16) ---------------------------------------------------------------------


def yearly_cutoffs(start: datetime, final: datetime) -> list[datetime]:
    """Ends of the expanding checkpoints: every anniversary of ``final`` after ``start``'s year, ending with ``final``.
    A 29 February ``final`` falls on 28 February in the other years."""

    def anniversary(year: int) -> datetime:
        if (final.month, final.day) == (2, 29) and not calendar.isleap(year):
            return final.replace(year=year, day=28)
        return final.replace(year=year)

    return [anniversary(year) for year in range(start.year + 1, final.year)] + [final]


def yearly_updates(
    selection: Path,
    features: Features,
    out_root: Path = MODELS_DIR,
    data_args: dict[str, Any] | None = None,
    cutoffs: list[datetime] | None = None,
) -> Path:
    """Plan §6 continuous training of the frozen winner: one checkpoint per added year, each warm
    started from the previous one and trained on the new year only, up to the final training cutoff
    (end of validation). The checkpoint list is written (frozen) before any of them predicts the test
    year; then every checkpoint scores that same year. Writes ``yearly_checkpoints.json`` and
    ``yearly_mae.parquet`` next to ``model_selection.json`` and returns the json's path.

    When ``yearly_checkpoints.json`` already exists, nothing is trained: the checkpoints it lists are
    scored again, so a run that failed after freezing them can be resumed."""
    selection_record = json.loads(selection.read_text())
    winner, splits = selection_record["winner"], Splits.from_json(selection_record["splits"])
    if winner not in ("lstm", "transformer"):
        # shortcut: only the sequence models' update (warm start) is implemented; add XGBoost's continued
        # boosting / TabPFN's growing context if one of them wins a future comparison
        raise NotImplementedError(f"yearly updates for {winner}")

    winner_dir = Path(selection_record["candidates"][winner])
    if not (winner_dir / "run.json").exists():
        # the selection stores the runs' paths where they were made, on the Modal Volume
        raise FileNotFoundError(f"run `fc-train yearly` on Modal: {winner_dir} is not on this machine")

    issue_times = features.table["issue_time"]
    if issue_times.max() < splits.test_end - H:
        raise ValueError(f"loaded data end at {issue_times.max()}, before the test year does; load all its months")

    checkpoints_path = selection.parent / "yearly_checkpoints.json"
    if checkpoints_path.exists():
        checkpoints = json.loads(checkpoints_path.read_text())["checkpoints"]
        log.info("%s exists: scoring its %d frozen checkpoints without training", checkpoints_path, len(checkpoints))
    else:
        checkpoints_record = _fit_checkpoints(selection, winner_dir, splits, features, out_root, data_args, cutoffs)
        # frozen before the test year is predicted
        checkpoints_path.write_text(json.dumps(checkpoints_record, indent=2, default=str))
        checkpoints = checkpoints_record["checkpoints"]

    curve = [
        predict_run(Path(checkpoint["run"]), features, "test").with_columns(
            cutoff=pl.lit(checkpoint["cutoff"]), years=pl.lit(checkpoint["years"])
        )
        for checkpoint in checkpoints
    ]
    pl.concat(curve).write_parquet(selection.parent / "yearly_mae.parquet")
    return checkpoints_path


def _fit_checkpoints(
    selection: Path,
    winner_dir: Path,
    splits: Splits,
    features: Features,
    out_root: Path,
    data_args: dict[str, Any] | None,
    cutoffs: list[datetime] | None,
) -> dict[str, Any]:
    """Train the yearly checkpoints of ``yearly_updates``; returns the record to freeze."""
    winner_run = _record(winner_dir)
    winner = winner_run["model"]
    data_args = {**(data_args or {}), "splits": "yearly", "selection": str(selection.absolute())}
    check_stations(winner_run, data_args)

    start = splits.start or datetime.fromisoformat(winner_run["data"]["train"]["first_issue_time"])
    if features.table["issue_time"].min() > start:
        raise ValueError(f"loaded data start after the winner's first training hour {start}; load all its months")

    # every update trains as long as the published refit (the epochs and learning rates chosen on validation)
    params = winner_run["config"] | model_class(winner).refit_config(winner_run["fit_info"])
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")

    checkpoints, previous_run, year_start = [], None, start
    for cutoff in cutoffs or yearly_cutoffs(start, splits.val_end):
        # train = the new year [year_start, cutoff); validation and calibration are not used; test = the plan's test year
        checkpoint_splits = Splits(
            train_end=cutoff, val_end=cutoff, cal_end=splits.cal_end, test_end=splits.test_end, start=year_start
        )
        checkpoint_params = params | {"init_from": str(previous_run / "model") if previous_run else None}
        run_id = f"yearly-{stamp}-{cutoff:%Y-%m-%d}"
        checkpoint_run = fit_run(winner, features, checkpoint_splits, checkpoint_params, out_root, run_id, data_args)

        trained_on = _record(checkpoint_run)["data"]["train"]
        checkpoints.append({
            "cutoff": cutoff.isoformat(),
            "run": str(checkpoint_run.absolute()),
            "warm_start_from": str(previous_run.absolute()) if previous_run else None,
            "first_issue_time": trained_on["first_issue_time"],
            "last_issue_time": trained_on["last_issue_time"],
            "samples": trained_on["rows"],
            "years": round((cutoff - start).days / 365.25, 2),
        })
        previous_run, year_start = checkpoint_run, cutoff

    return {
        "created": datetime.now(UTC).isoformat(),
        "git_commit": git_commit(),
        "model": winner,
        "update": "warm start from the previous checkpoint, train on the new year",
        "params": params,
        "checkpoints": checkpoints,
    }


# --- monthly retraining (#15) -----------------------------------------------------------------

CALIBRATION = timedelta(days=365)  # a full year, so the intervals cover every season


def retrain_month(
    cutoff: datetime, features_dir: Path = FEATURES_DIR, models_dir: Path = MODELS_DIR, calibration: timedelta = CALIBRATION
) -> Path:
    """Retrain the published model of the newest comparison for the month starting at ``cutoff``, with the
    labels known by then: from scratch, with the same config (the refit's epochs), on everything from its
    first training hour up to ``cutoff - calibration`` (#16: warm-started updates lost 5-6 % on temperature
    to a retrain on all the data), then calibrate the intervals on [cutoff - calibration, cutoff). The record
    is checked to load as the hourly predictor loads it and only then moved to ``comparison/<id>/monthly/
    YYYY-MM/published_model.json``, which makes it active. Returns its path; a month already published is
    kept as it is (one version per month)."""
    from forecast_correction.live import load_bundle, newest_published

    if cutoff != cutoff.replace(day=1, hour=0, minute=0, second=0, microsecond=0):
        raise ValueError(f"the cutoff starts a month, got {cutoff}")
    month = f"{cutoff:%Y-%m}"
    base_path = newest_published(models_dir, monthly=False)
    published = base_path.parent / "monthly" / month / "published_model.json"
    if published.exists():
        log.info("%s is already published; not retraining", published)
        return published

    base = json.loads(base_path.read_text())
    base_run = _record(models_dir / base["model"] / base["version"])  # as load_bundle finds it, on any mount
    train_start = datetime.fromisoformat(base_run["data"]["train"]["first_issue_time"])
    cal_start = cutoff - calibration
    if cal_start <= datetime.fromisoformat(base["training_cutoff"]) + H:
        raise ValueError(f"{base_path} is trained up to {base['training_cutoff']}: nothing new before {cal_start}")

    first, last = f"{train_start:%Y-%m}", f"{cutoff - H:%Y-%m}"
    stems = month_stems(first, last, features_dir)
    expected = (cutoff.year - train_start.year) * 12 + cutoff.month - train_start.month
    if len(stems) != expected:
        raise FileNotFoundError(f"{expected} feature months {first} … {last} needed, found {[s.name for s in stems]}")
    f = load_features(stems, base.get("stations"))
    if f.table["issue_time"].max() < cutoff - H:
        raise ValueError(f"features end at {f.table['issue_time'].max()}, before {cutoff - H}; rebuild {last}")
    # outcomes observed after the cutoff are not known to a run at the cutoff, not even for calibration
    f = Features(mask_labels_after(f.table, cutoff - H), f.seq)

    splits = Splits(train_end=cal_start, val_end=cal_start, cal_end=cutoff, start=train_start)
    data_args = {"months": f"{first}:{last}", "example": False, "stations": base.get("stations"), "splits": "monthly"}
    run_id = f"monthly-{month}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    run = fit_run(base["model"], f, splits, base_run["config"], models_dir, run_id, data_args)

    candidate = calibrate_run(run, f, data_args=data_args, out=published.with_name("candidate.json"))
    record = json.loads(candidate.read_text()) | {
        "retrain": {
            "cutoff": cutoff.isoformat(),
            "train": [train_start.isoformat(), cal_start.isoformat()],  # half-open issue-time windows
            "calibration": [cal_start.isoformat(), cutoff.isoformat()],
            "config_from": str(base_path),
        }
    }
    candidate.write_text(json.dumps(record, indent=2, default=str))
    load_bundle(candidate, models_dir)  # the hourly predictor can load it, or it is not published
    candidate.replace(published)
    log.info("published %s (%s %s)", published, record["model"], record["version"])
    return published
