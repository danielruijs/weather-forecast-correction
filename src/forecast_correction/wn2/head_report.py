"""Score the WN2 head (#17 step 3) against the core candidates, with the project's own rules. Project environment
(polars); run on Modal next to the runs: ``uv run modal run -m forecast_correction.modal_train::wn2_report``.

- **Validation:** ``rank_models`` (the selection rule: mean RMSE skill over the 8 outputs on hours every model
  predicts) over the core candidates of #12 and the WN2 runs. This is how the head would have ranked; the core
  selection itself is not redone, the head is an extension kept separate.
- **Test year:** the same score, MAE per output and the skill per output, for reporting only (never to choose).
- **Effect of the latents:** head − control per seed (same code, data, splits and seed; only ``use_latents``
  differs), against the spread between seeds.

Writes ``report.json`` and ``report.md`` to ``out_dir``.
"""

import json
from pathlib import Path

import polars as pl

from forecast_correction.config import MODELS_DIR
from forecast_correction.models.predictions import metrics, rank_models

CORE = {"raw": "raw/v1", "rolling_bias": "rolling_bias/v1", "xgboost": "xgboost/v2", "lstm": "lstm/v2",
        "transformer": "transformer/v1"}
WN2 = {"wn2_head_s0": "wn2_transformer/head_s0", "wn2_head_s1": "wn2_transformer/head_s1",
       "wn2_ctrl_s0": "wn2_transformer/ctrl_s0", "wn2_ctrl_s1": "wn2_transformer/ctrl_s1"}
# the one follow-up, fixed after the first runs overfit: the latents' 16 leading principal components
PCA = {"wn2_pca16_s0": "wn2_transformer/pca16_s0", "wn2_pca16_s1": "wn2_transformer/pca16_s1"}
PAIRS = (("wn2_head_s0", "wn2_ctrl_s0"), ("wn2_head_s1", "wn2_ctrl_s1"))
PCA_PAIRS = (("wn2_pca16_s0", "wn2_ctrl_s0"), ("wn2_pca16_s1", "wn2_ctrl_s1"))


def _rows(runs: dict[str, str], split: str, models_dir: Path) -> pl.DataFrame:
    parts = []
    for label, rel in runs.items():
        p = models_dir / rel / f"predictions_{split}.parquet"
        parts.append(pl.read_parquet(p).with_columns(model=pl.lit(label)))
    return pl.concat(parts, how="diagonal_relaxed")


def _scores(rank: pl.DataFrame) -> dict[str, float]:
    return {r["model"]: float(r["score"]) for r in rank.iter_rows(named=True)}


def effect(scores: dict[str, float], pairs=PAIRS) -> dict:
    """Head − control per seed, their mean, and the seed spread of each arm."""
    diffs = [scores[h] - scores[c] for h, c in pairs]
    return {"head_minus_control": diffs, "mean": sum(diffs) / len(diffs),
            "seed_spread_head": abs(scores[pairs[0][0]] - scores[pairs[1][0]]),
            "seed_spread_control": abs(scores[pairs[0][1]] - scores[pairs[1][1]])}


def report(out_dir: Path, models_dir: Path = MODELS_DIR, with_pca: bool = True) -> dict:
    runs = {**CORE, **WN2, **(PCA if with_pca else {})}
    out: dict = {"runs": runs}
    for split in ("val", "test"):
        rows = _rows(runs, split, models_dir)
        rank = rank_models(rows, models=list(runs))
        scores = _scores(rank)
        m = metrics(rows)
        out[split] = {
            "ranking": rank.select("model", "score", "n").to_dicts(),
            "effect_of_latents": effect(scores),
            **({"effect_of_pca16_latents": effect(scores, PCA_PAIRS)} if with_pca else {}),
            "per_output": m.select("model", "variable", "horizon_h", "n", "mae", "mae_raw", "skill", "skill_rmse").to_dicts(),
        }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(out, indent=2, default=str))
    (out_dir / "report.md").write_text(markdown(out))
    return out


def markdown(r: dict) -> str:
    lines = []
    for split, title in (("val", "Validation (2023-11-23 → 2024-11-22): the selection rule"),
                         ("test", "Test year (2025-11-23 → 2026-11-22): reporting only")):
        d = r[split]
        lines += [f"### {title}", "", "| rank | model | score (mean RMSE skill, 8 outputs) |", "|---|---|---|"]
        lines += [f"| {i + 1} | {x['model']} | {x['score']:.4f} |" for i, x in enumerate(d["ranking"])]
        for key, name in (("effect_of_latents", "All 512 latents"), ("effect_of_pca16_latents", "16 principal components")):
            if key in d:
                e = d[key]
                lines += ["", f"{name} (head − control): seed 0 {e['head_minus_control'][0]:+.4f}, seed 1 {e['head_minus_control'][1]:+.4f}, "
                              f"mean {e['mean']:+.4f}; seed spread: head {e['seed_spread_head']:.4f}, control {e['seed_spread_control']:.4f}"]
        lines.append("")
        per = pl.DataFrame(d["per_output"])
        want = [w for w in ("transformer", "wn2_ctrl_s0", "wn2_ctrl_s1", "wn2_head_s0", "wn2_head_s1", "wn2_pca16_s0", "wn2_pca16_s1")
                if w in set(per["model"])]
        tab = (per.filter(pl.col("model").is_in(want))
               .with_columns(out=pl.col("variable") + " +" + pl.col("horizon_h").cast(pl.String) + " h")
               .pivot(on="model", index=["variable", "horizon_h", "out"], values="mae").sort("variable", "horizon_h"))
        lines += ["MAE per output (°C, mm/h):", "", "| output | " + " | ".join(want) + " |", "|---|" + "---|" * len(want)]
        cell = lambda v: "–" if v is None else f"{v:.4f}"  # noqa: E731  (a model without rows for an output)
        lines += [f"| {row['out']} | " + " | ".join(cell(row.get(w)) for w in want) + " |" for row in tab.iter_rows(named=True)]
        lines.append("")
    return "\n".join(lines)
