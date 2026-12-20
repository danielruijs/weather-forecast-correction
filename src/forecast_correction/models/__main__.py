"""Train and evaluate models on feature files (see models/README.md).

    uv run fc-train fit xgboost --months 2025-03:2025-06 --stations 98230,188790
    uv run fc-train fit lstm --months 2025-03:2025-06 --param max_epochs=10 --param d_model=32
    uv run fc-train predict data/models/xgboost/<run_id> --split test --months 2025-03:2025-06
    uv run fc-train compare data/models/raw/<run_id> data/models/xgboost/<run_id> ...   # freeze the winner
    uv run fc-train refit data/models/comparison/<id>/model_selection.json --months 2016-11:2024-11
    uv run fc-train calibrate data/models/<winner>/<refit_id> --months 2024-10:2025-11
    uv run fc-train report data/models/comparison/<id>/model_selection.json data/models/<winner>/<refit_id>
    uv run fc-train yearly data/models/comparison/<id>/model_selection.json --months 2016-11:2026-11
    uv run fc-train retrain --cutoff 2026-12      # monthly: retrain on all data, calibrate, publish the active model
    uv run fc-train tabpfn-bench --months 2025-03:2025-06 --station 98230 --label err_t2m_1h
    uv run fc-train tabpfn-download        # once: license + weights to data/pretrained/tabpfn/
    uv run fc-train models
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from forecast_correction.features.builder import LABELS
from forecast_correction.models.base import REGISTRY, model_class
from forecast_correction.models.data import (
    EXAMPLE_STEM,
    FEATURES_DIR,
    PLAN_SPLITS,
    Splits,
    load_features,
    month_stems,
    select,
)
from forecast_correction.models.runner import (
    COMPARISONS_DIR,
    MODELS_DIR,
    calibrate_run,
    compare_runs,
    fit_run,
    predict_run,
    refit_winner,
    retrain_month,
    yearly_updates,
)


def _param(s: str) -> tuple[str, Any]:
    key, _, value = s.partition("=")
    try:
        return key, json.loads(value)
    except json.JSONDecodeError:
        return key, value


def _data_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("data")
    src = g.add_mutually_exclusive_group(required=True)
    src.add_argument("--months", help="FIRST:LAST months of feature files, e.g. 2025-03:2025-06")
    src.add_argument("--example", action="store_true", help="the committed 2-station x 1-day example (smoke runs)")
    g.add_argument("--features-dir", type=Path, default=FEATURES_DIR)
    g.add_argument("--stations", help="comma-separated station ids (default: all)")
    g.add_argument(
        "--splits",
        choices=("auto", "plan", "pilot"),
        default="auto",
        help="plan = §6 dates; pilot = consecutive blocks of the loaded range (--fractions); auto = plan if the data reach "
        "the plan's validation year, else pilot",
    )
    g.add_argument("--fractions", default="0.6,0.2,0.1,0.1", help="pilot train,val,cal,test fractions")


def _load(args: argparse.Namespace):
    stations = [int(s) for s in args.stations.split(",")] if args.stations else None
    stems = [EXAMPLE_STEM] if args.example else month_stems(*args.months.split(":"), args.features_dir)
    f = load_features(stems, stations)
    t = f.table["issue_time"]
    covers_plan = t.min() < PLAN_SPLITS.train_end and t.max() >= PLAN_SPLITS.val_end
    use_plan = args.splits == "plan" or (args.splits == "auto" and covers_plan)
    if use_plan:
        splits = PLAN_SPLITS
    else:
        splits = Splits.chronological(t.min(), t.max(), [float(x) for x in args.fractions.split(",")])
    data_args = {"months": args.months, "example": args.example, "stations": stations, "splits": "plan" if use_plan else "pilot"}
    return f, splits, data_args


def main() -> None:
    parser = argparse.ArgumentParser(prog="fc-train", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("fit", help="fit on train, tune/early-stop on val, save, reload and evaluate on val")
    p.add_argument("model", choices=sorted(REGISTRY))
    p.add_argument("--param", action="append", type=_param, default=[], help="config field=value (JSON values)")
    p.add_argument("--out", type=Path, default=MODELS_DIR)
    p.add_argument("--run-id")
    _data_args(p)

    p = sub.add_parser("predict", help="predict a split with a saved run, write predictions and metrics")
    p.add_argument("run_dir", type=Path)
    p.add_argument("--split", choices=("train", "val", "cal", "test"), default="val")
    _data_args(p)

    p = sub.add_parser("compare", help="rank candidate runs on validation and freeze the winner (model_selection.json)")
    p.add_argument("run_dirs", type=Path, nargs="+")
    p.add_argument("--out", type=Path, default=COMPARISONS_DIR)

    p = sub.add_parser("refit", help="refit the frozen winner of a model_selection.json on train + validation")
    p.add_argument("selection", type=Path)
    p.add_argument("--out", type=Path, default=MODELS_DIR)
    _data_args(p)

    p = sub.add_parser("calibrate", help="fit 90%% intervals on the calibration split and write published_model.json")
    p.add_argument("run_dir", type=Path)
    _data_args(p)

    p = sub.add_parser("report", help="test-year table and figures of a comparison (needs every run's metrics_test)")
    p.add_argument("selection", type=Path)
    p.add_argument("final_run", type=Path, help="the refit, calibrated winner with predictions_test.parquet")
    p.add_argument("--models-root", type=Path, default=MODELS_DIR, help="where runs live locally, if paths in the selection do not exist")
    p.add_argument("--out", type=Path, help="default: next to model_selection.json")
    p.add_argument("--station", type=int, help="station for the station-week figure (default Stockholm, 98230)")
    p.add_argument("--week", type=lambda s: datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=UTC), help="first day, YYYY-MM-DD")

    p = sub.add_parser(
        "yearly",
        help="yearly-update checkpoints of the frozen winner, scored on the test year (plan §6). Run it on Modal, where "
        "the selection's run paths are; a rerun only scores the checkpoints already frozen",
    )
    p.add_argument("selection", type=Path)
    p.add_argument("--out", type=Path, default=MODELS_DIR)
    _data_args(p)

    p = sub.add_parser(
        "retrain",
        help="monthly retraining (#15): retrain the published model from scratch up to a year before the cutoff, calibrate on "
        "that year and publish it as the active model; a month already published is left as it is",
    )
    p.add_argument("--cutoff", help="YYYY-MM: the month it is published for, using what is known at its start (default: this month)")
    p.add_argument("--features-dir", type=Path, default=FEATURES_DIR)

    p = sub.add_parser("tabpfn-bench", help="time one TabPFN context and estimate the full run")
    p.add_argument("--station", type=int, required=True)
    p.add_argument("--label", choices=LABELS, default=LABELS[0])
    p.add_argument("--param", action="append", type=_param, default=[])
    p.add_argument("--out", type=Path, default=MODELS_DIR / "tabpfn")
    _data_args(p)

    sub.add_parser("models", help="list models and their config fields")
    sub.add_parser("tabpfn-download", help="accept the TabPFN-3.5 license and download the weights to data/pretrained/tabpfn/")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.cmd == "models":
        from dataclasses import fields

        for name in sorted(REGISTRY):
            cfg = model_class(name).Config()
            print(f"{name}: " + ", ".join(f"{fl.name}={getattr(cfg, fl.name)!r}" for fl in fields(cfg)))
        return

    if args.cmd == "tabpfn-download":
        from forecast_correction.models.tabpfn_station import download_weights

        print(f"TabPFN weights in {download_weights()}")
        return

    if args.cmd == "compare":
        print(compare_runs(args.run_dirs, args.out))
        return
    if args.cmd == "retrain":
        month = args.cutoff or f"{datetime.now(UTC):%Y-%m}"
        print(retrain_month(datetime.strptime(month, "%Y-%m").replace(tzinfo=UTC), args.features_dir))
        return
    if args.cmd == "report":
        from forecast_correction.models.report import report

        print(report(args.selection, args.final_run, args.models_root, args.out, args.station, args.week))
        return

    f, splits, data_args = _load(args)  # refit, calibrate and yearly use the splits of their selection / run
    if args.cmd == "refit":
        print(refit_winner(args.selection, f, args.out, data_args))
    elif args.cmd == "yearly":
        from forecast_correction.models.report import yearly_updates_figure

        path = yearly_updates(args.selection, f, args.out, data_args)
        mae = pl.read_parquet(path.parent / "yearly_mae.parquet")
        # the published model's test metrics, when `report` has already written them
        test_metrics = path.parent / "test_metrics.parquet"
        published = None
        if test_metrics.exists():
            published = pl.read_parquet(test_metrics).filter(pl.col("label").str.ends_with("(refit, published)"))
            published = published if published.height else None
        yearly_updates_figure(mae, path.parent / "yearly_updates.png", json.loads(path.read_text())["model"], published)
        print(path)
    elif args.cmd == "calibrate":
        print(calibrate_run(args.run_dir, f, data_args=data_args))
    elif args.cmd == "fit":
        run_dir = fit_run(args.model, f, splits, dict(args.param), args.out, args.run_id, data_args)
        print(run_dir)
    elif args.cmd == "predict":
        predict_run(args.run_dir, f, args.split, splits if args.splits != "auto" else None, data_args)
        print(args.run_dir / f"predictions_{args.split}.parquet")
    else:
        from forecast_correction.models.tabpfn_station import TabPFNStation

        model = TabPFNStation(**dict(args.param))
        model.fit(select(f, splits, "train"))
        val = select(f, splits, "val").table
        query = val.filter(val["station_id"] == args.station)
        result = model.benchmark(args.station, args.label, query) | {"data": data_args, "splits": splits.to_json()}
        args.out.mkdir(parents=True, exist_ok=True)
        path = args.out / f"bench-{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
        path.write_text(json.dumps(result, indent=2, default=str))
        print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
