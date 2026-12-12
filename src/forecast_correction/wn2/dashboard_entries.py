"""Dashboard entries for the WN2 extension (#17): its offline evaluation, shown next to the live forecasts.

The dashboard only reads its cache (``dashboard.py``); this builds the WN2 entries once from the stored runs and
the head report (``head_report.py``), and ``modal_train::wn2_dashboard`` writes them. The hourly predictor writes
with ``Dict.update``, so these keys stay until replaced.

- ``"wn2"``: what the extension is, the validation/test scores of the Transformer and the WN2 runs, the latents'
  effect (head − control per seed), and test-year MAE per horizon over all stations;
- ``"wn2:station:<station_id>"``: the same MAE table for one station.

Modal Dict entries expire after 7 days without reads or writes, and the hourly predictor rewrites only its own keys,
so ``refresh`` rewrites these daily from the saved ``dashboard.json`` (``modal_wn2::refresh_dashboard``).

MAE compares raw MEPS, the selected Transformer and the WN2 head on the same hours (where both models predict and
the outcome is known). Numbers are finite or null (JSON has no NaN).
"""

import math
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from forecast_correction.models.predictions import metrics

HEAD = ("wn2_pca16_s0", "wn2_transformer/pca16_s0")  # the WN2 head shown: 16 PCs, best of the WN2 runs on validation
BASE = ("transformer", "transformer/v1")
VAR_KEYS = {"t2m": "temperature_c", "precip": "precipitation_mm_h"}
LABELS = {"transformer": "Transformer (selected model)", "wn2_ctrl_s0": "Transformer, retrained (control, seed 0)",
          "wn2_ctrl_s1": "Transformer, retrained (control, seed 1)", "wn2_head_s0": "WN2 head, all 512 latents (seed 0)",
          "wn2_head_s1": "WN2 head, all 512 latents (seed 1)", "wn2_pca16_s0": "WN2 head, 16 principal components (seed 0)",
          "wn2_pca16_s1": "WN2 head, 16 principal components (seed 1)"}
ABOUT = ("Offline evaluation, not a live forecast. The WN2 head is the selected Transformer with one extra input: the "
         "station's representation from Google DeepMind's frozen WeatherNext 2 model (WeatherNextCyclones Mini), run on "
         "ERA5 reanalysis 9 hours or more before the issue time. Trained up to 2023-11-22 and chosen on the validation "
         "year like every model; the test year is reported only. Going live would need the representation from "
         "ECMWF's real-time analysis, which is not built yet.")
SPLITS = {"val": "2023-11-23 – 2024-11-22", "test": "2025-11-23 – 2026-11-22"}


def _num(v):
    return None if v is None or (isinstance(v, float) and not math.isfinite(v)) else float(v)


def _common_rows(models_dir: Path) -> pl.DataFrame:
    """Test-year rows of the Transformer and the WN2 head on the hours both predict with a known outcome."""
    key = ["station_id", "issue_time", "variable", "horizon_h"]
    parts = []
    for label, rel in (BASE, HEAD):
        rows = pl.read_parquet(models_dir / rel / "predictions_test.parquet").with_columns(model=pl.lit(label))
        parts.append(rows.filter(pl.col("pred_err").is_not_null() & pl.col("pred_err").is_not_nan()
                                 & pl.col("err").is_not_null() & pl.col("err").is_not_nan()))
    both = parts[0].select(key).join(parts[1].select(key), on=key, how="inner")
    return pl.concat([p.join(both, on=key, how="semi") for p in parts], how="diagonal_relaxed")  # a calibrated run has lower/upper


def _by_horizon(m: pl.DataFrame) -> list[dict]:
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
            base, head = by.get(BASE[0]), by.get(HEAD[0])
            item[key] = {"n": int(base["n"]) if base else 0, "raw": _num(base["mae_raw"]) if base else None,
                         "transformer": _num(base["mae"]) if base else None, "wn2": _num(head["mae"]) if head else None}
        out.append(item)
    return out


def build_entries(models_dir: Path, report: dict, now: datetime | None = None) -> dict[str, object]:
    rows = _common_rows(models_dir)
    overall = metrics(rows)
    per_station = metrics(rows, by=("model", "station_id", "variable", "horizon_h"))
    scores = {split: {r["model"]: r["score"] for r in report[split]["ranking"]} for split in ("val", "test")}
    models = [{"key": k, "label": LABELS[k], "val_score": _num(scores["val"].get(k)), "test_score": _num(scores["test"].get(k)),
               "shown": k in (BASE[0], HEAD[0])}
              for k in LABELS if k in scores["val"]]
    effect = {}
    for key, name in (("effect_of_latents", "all_512"), ("effect_of_pca16_latents", "pca16")):
        if key in report["val"]:
            effect[name] = {split: {"per_seed": [_num(x) for x in report[split][key]["head_minus_control"]],
                                    "mean": _num(report[split][key]["mean"]),
                                    "seed_spread": _num(max(report[split][key]["seed_spread_head"], report[split][key]["seed_spread_control"]))}
                            for split in ("val", "test")}
    entries: dict[str, object] = {"wn2": {
        "about": ABOUT, "splits": SPLITS, "head": HEAD[0], "head_label": LABELS[HEAD[0]], "models": models, "effect": effect,
        "test_by_horizon": _by_horizon(overall), "stations": int(rows["station_id"].n_unique()),
        "generated_at": (now or datetime.now(UTC)).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }}
    for (sid,), m in per_station.group_by(["station_id"]):
        entries[f"wn2:station:{sid}"] = {"station_id": str(sid), "test_by_horizon": _by_horizon(m)}
    return entries


def refresh(path: Path, cache) -> int:
    """Write the saved entries (``build_entries``' output as JSON) into ``cache`` again; 0 if there are none."""
    import json

    if not path.exists():
        return 0
    entries = json.loads(path.read_text())
    if "wn2" not in entries:
        raise ValueError(f"{path} has no 'wn2' entry; not the WN2 dashboard entries")
    cache.update(entries)
    return len(entries)
