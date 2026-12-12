"""Score the WN2 head (#17 step 3) against the core candidates, with the project's own rules. Project environment
(polars); run on Modal next to the runs: ``uv run modal run -m forecast_correction.modal_wn2::wn2_report``.

- **Validation:** ``rank_models`` (the selection rule: mean RMSE skill over the 8 outputs on hours every model
  predicts) over the core candidates of #12 and the WN2 runs. This is how the heads would have ranked; the core
  selection itself is not redone, the head is an extension kept separate.
- **Test year:** the same score, MAE per output and the skill per output, for reporting only (never to choose).
- **Effect of the latents:** per arm (``runs.ARMS``), head − control per seed (only the latents differ), against the
  spread between seeds.

Writes ``report.json`` and ``report.md`` to ``out_dir``.
"""

import json
from pathlib import Path

import polars as pl

from forecast_correction.config import MODELS_DIR
from forecast_correction.models.predictions import metrics, rank_models
from forecast_correction.wn2.runs import ARMS, BASE, PATHS, WN2, Arm

SPLIT_TITLES = {"val": "Validation (2023-11-23 → 2024-11-22): the selection rule",
                "test": "Test year (2025-11-23 → 2026-11-22): reporting only"}


def _rows(runs: dict[str, str], split: str, models_dir: Path) -> pl.DataFrame:
    parts = []
    for label, rel in runs.items():
        p = models_dir / rel / f"predictions_{split}.parquet"
        parts.append(pl.read_parquet(p).with_columns(model=pl.lit(label)))
    return pl.concat(parts, how="diagonal_relaxed")


def _scores(rank: pl.DataFrame) -> dict[str, float]:
    return {r["model"]: float(r["score"]) for r in rank.iter_rows(named=True)}


def effect(scores: dict[str, float], arm: Arm) -> dict:
    """Head − control per seed, their mean, and the seed spread (max − min) of each side."""
    diffs = [scores[h] - scores[c] for h, c in zip(arm.heads, arm.controls)]
    spread = lambda keys: max(scores[k] for k in keys) - min(scores[k] for k in keys)  # noqa: E731
    return {"label": arm.label, "head_minus_control": diffs, "mean": sum(diffs) / len(diffs),
            "seed_spread_head": spread(arm.heads), "seed_spread_control": spread(arm.controls)}


def report(out_dir: Path, models_dir: Path = MODELS_DIR, runs: dict[str, str] = PATHS) -> dict:
    out: dict = {"runs": runs}
    for split in SPLIT_TITLES:
        rows = _rows(runs, split, models_dir)
        rank = rank_models(rows, models=list(runs))
        scores = _scores(rank)
        m = metrics(rows)
        out[split] = {
            "ranking": rank.select("model", "score", "n").to_dicts(),
            "effects": {arm.key: effect(scores, arm) for arm in ARMS if all(k in scores for k in arm.heads + arm.controls)},
            "per_output": m.select("model", "variable", "horizon_h", "n", "mae", "mae_raw", "skill", "skill_rmse").to_dicts(),
        }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(out, indent=2, default=str))
    (out_dir / "report.md").write_text(markdown(out))
    return out


def markdown(r: dict) -> str:
    lines = []
    for split, title in SPLIT_TITLES.items():
        d = r[split]
        lines += [f"### {title}", "", "| rank | model | score (mean RMSE skill, 8 outputs) |", "|---|---|---|"]
        lines += [f"| {i + 1} | {x['model']} | {x['score']:.4f} |" for i, x in enumerate(d["ranking"])]
        lines.append("")
        for e in d.get("effects", {}).values():
            per_seed = ", ".join(f"seed {i} {v:+.4f}" for i, v in enumerate(e["head_minus_control"]))
            lines.append(f"{e['label']} (head − control): {per_seed}, mean {e['mean']:+.4f}; "
                         f"seed spread: head {e['seed_spread_head']:.4f}, control {e['seed_spread_control']:.4f}")
        lines.append("")
        per = pl.DataFrame(d["per_output"])
        want = [w for w in (BASE, *WN2) if w in set(per["model"])]
        tab = (per.filter(pl.col("model").is_in(want))
               .with_columns(out=pl.col("variable") + " +" + pl.col("horizon_h").cast(pl.String) + " h")
               .pivot(on="model", index=["variable", "horizon_h", "out"], values="mae").sort("variable", "horizon_h"))
        cell = lambda v: "–" if v is None else f"{v:.4f}"  # noqa: E731  (a model without rows for an output)
        lines += ["MAE per output (°C, mm/h):", "", "| output | " + " | ".join(want) + " |", "|---|" + "---|" * len(want)]
        lines += [f"| {row['out']} | " + " | ".join(cell(row.get(w)) for w in want) + " |" for row in tab.iter_rows(named=True)]
        lines.append("")
    return "\n".join(lines)
