"""Dashboard entries for the WN2 extension (#17): its offline evaluation, shown next to the live forecasts.

The dashboard only reads its cache (``dashboard.py``); this builds the WN2 entries once from the stored runs and
the head report (``head_report.py``), and ``modal_wn2::wn2_dashboard`` writes them. The hourly predictor writes
with ``Dict.update``, so these keys stay until replaced.

- ``"wn2"``: what the extension is, the validation/test scores of the Transformer and the WN2 runs, the latents'
  effect (head − control per seed), and test-year MAE per horizon over all stations;
- ``"wn2:station:<station_id>"``: the same MAE table for one station.

Modal Dict entries expire after 7 days without reads or writes, and the hourly predictor rewrites only its own keys,
so ``dashboard_refresh.refresh`` rewrites these daily from the saved ``dashboard.json`` (``modal_wn2::refresh_dashboard``).

The WN2 head shown is the head run with the best validation score (the selection rule; the test year never chooses).
MAE compares raw MEPS, the #12 winner's Transformer run and that head on the same hours (where both models predict and
the outcome is known). Runs, paths and labels come from ``runs.py``. Numbers are finite or null (JSON has no NaN).
"""

import math
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from forecast_correction.models.predictions import metrics
from forecast_correction.wn2.runs import BASE, HEADS, LABELS, PATHS

VAR_KEYS = {"t2m": "temperature_c", "precip": "precipitation_mm_h"}
ABOUT = ("Offline evaluation, not a live forecast. The WN2 heads give the Transformer one extra input: the station's "
         "representation from Google DeepMind's frozen WeatherNext 2 model (WeatherNextCyclones Mini), run on ERA5 "
         "reanalysis 9 hours or more before the issue time; either the whole Transformer is retrained with it, or only a "
         "new head is trained on the frozen #12 Transformer. Every run here is trained up to 2023-11-22 and judged on "
         "the validation year; the test year is reported only. The published forecast model is the winning Transformer "
         "refit on more data, so its own test-year scores differ. Going live would need the representation from "
         "ECMWF's real-time analysis, which is not built yet.")
SPLITS = {"val": "2023-11-23 – 2024-11-22", "test": "2025-11-23 – 2026-11-22"}


def _num(v):
    return None if v is None or (isinstance(v, float) and not math.isfinite(v)) else float(v)


def best_head(report: dict) -> str:
    """The head run with the best validation score."""
    val = {r["model"]: r["score"] for r in report["val"]["ranking"]}
    return max((k for k in HEADS if k in val), key=val.__getitem__)


def _common_rows(models_dir: Path, head: str) -> pl.DataFrame:
    """Test-year rows of the Transformer and the WN2 head on the hours both predict with a known outcome."""
    key = ["station_id", "issue_time", "variable", "horizon_h"]
    parts = []
    for label, rel in ((BASE, PATHS[BASE]), (head, PATHS[head])):
        rows = pl.read_parquet(models_dir / rel / "predictions_test.parquet").with_columns(model=pl.lit(label))
        parts.append(rows.filter(pl.col("pred_err").is_not_null() & pl.col("pred_err").is_not_nan()
                                 & pl.col("err").is_not_null() & pl.col("err").is_not_nan()))
    both = parts[0].select(key).join(parts[1].select(key), on=key, how="inner")
    return pl.concat([p.join(both, on=key, how="semi") for p in parts], how="diagonal_relaxed")  # a calibrated run has lower/upper


def _by_horizon(m: pl.DataFrame, head: str) -> list[dict]:
    """``metrics`` rows (one model per row) → ``[{horizon_h, n, temperature_c: {raw, transformer, wn2}, ...}]``."""
    out = []
    for h in sorted(m["horizon_h"].unique().to_list()):
        item: dict = {"horizon_h": int(h)}
        for var, key in VAR_KEYS.items():
            sub = m.filter((pl.col("horizon_h") == h) & (pl.col("variable") == var))
            if not sub.height:
                item[key] = None
                continue
            by = {r["model"]: r for r in sub.iter_rows(named=True)}
            base, wn2 = by.get(BASE), by.get(head)
            item[key] = {"n": int(base["n"]) if base else 0, "raw": _num(base["mae_raw"]) if base else None,
                         "transformer": _num(base["mae"]) if base else None, "wn2": _num(wn2["mae"]) if wn2 else None}
        out.append(item)
    return out


def build_entries(models_dir: Path, report: dict, now: datetime | None = None) -> dict[str, object]:
    head = best_head(report)
    rows = _common_rows(models_dir, head)
    overall = metrics(rows)
    per_station = metrics(rows, by=("model", "station_id", "variable", "horizon_h"))
    scores = {split: {r["model"]: r["score"] for r in report[split]["ranking"]} for split in ("val", "test")}
    models = [{"key": k, "label": LABELS[k], "val_score": _num(scores["val"].get(k)), "test_score": _num(scores["test"].get(k)),
               "shown": k in (BASE, head)}
              for k in LABELS if k in scores["val"]]
    effect = {
        key: {"label": e["label"],
              **{split: {"per_seed": [_num(x) for x in report[split]["effects"][key]["head_minus_control"]],
                         "mean": _num(report[split]["effects"][key]["mean"]),
                         "seed_spread": _num(max(report[split]["effects"][key]["seed_spread_head"],
                                                 report[split]["effects"][key]["seed_spread_control"]))}
                 for split in ("val", "test")}}
        for key, e in report["val"]["effects"].items()}
    entries: dict[str, object] = {"wn2": {
        "about": ABOUT, "splits": SPLITS, "head": head, "head_label": LABELS[head], "models": models, "effect": effect,
        "test_by_horizon": _by_horizon(overall, head), "stations": int(rows["station_id"].n_unique()),
        "generated_at": (now or datetime.now(UTC)).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }}
    for (sid,), m in per_station.group_by(["station_id"]):
        entries[f"wn2:station:{sid}"] = {"station_id": str(sid), "test_by_horizon": _by_horizon(m, head)}
    return entries
