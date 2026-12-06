"""Test-year report of a model comparison (#12): one table with every model's training cutoff, and the
plan's three figures (§8). Reads ``metrics_test.parquet`` of every candidate and of the final
(refit, calibrated) run, and the final run's ``predictions_test.parquet``; writes next to
``model_selection.json`` unless ``out`` is given::

    test_metrics.parquet     every metric, per model x variable x horizon, with training cutoff
    test_metrics.md          MAE per horizon and the RMSE score, one row per model
    mae_by_horizon.png       MAE per horizon, every model (raw MEPS included), temperature and precipitation
    station_week.png         one station-week: observed, raw MEPS, corrected forecast with its 90 % interval
    station_map.png          per-station MAE improvement of the final model over raw MEPS
"""

from __future__ import annotations

import itertools
import json
import math
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

from forecast_correction.config import SMHI_DIR
from forecast_correction.features.builder import HORIZONS

# dataviz reference palette: categorical slots in fixed order (validated, light mode), text inks, diverging poles
SLOTS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
INK, INK_2, GRID = "#191919", "#666666", "#e5e5e5"
DIVERGING = ("#ec4647", "#efefef", "#257de0")  # worse (red), no change (gray), better (blue)
UNITS = {"t2m": "°C", "precip": "mm/h"}
NAMES = {"t2m": "Temperature", "precip": "Precipitation"}


def _local(path: str, models_root: Path) -> Path:
    """A run path from ``model_selection.json``; written on Modal as /data/models/<model>/<run>.
    shortcut: falls back to models_root/<model>/<run> when the stored path does not exist here."""
    p = Path(path)
    return p if p.exists() else models_root / p.parent.name / p.name


def _runs(selection: Path, final_run: Path, models_root: Path) -> list[tuple[str, Path]]:
    sel = json.loads(selection.read_text())
    runs = [(name, _local(p, models_root)) for name, p in sel["candidates"].items()]
    return [*runs, (f"{sel['winner']} (refit)", final_run)]


def test_table(selection: Path, final_run: Path, models_root: Path) -> pl.DataFrame:
    """Test metrics of every candidate and the final run, labelled with their training cutoff."""
    parts = []
    for label, run in _runs(selection, final_run, models_root):
        record = json.loads((run / "run.json").read_text())
        parts.append(
            pl.read_parquet(run / "metrics_test.parquet").with_columns(
                label=pl.lit(label), training_cutoff=pl.lit(record["data"]["train"]["last_issue_time"])
            )
        )
    return pl.concat(parts, how="diagonal_relaxed")


def _markdown(t: pl.DataFrame) -> str:
    cols = [f"{NAMES[v]} +{h} h" for v in UNITS for h in HORIZONS]
    lines = [
        "| model | trained up to | " + " | ".join(cols) + " | RMSE score |",
        "|---|---|" + "---|" * (len(cols) + 1),
    ]
    for (label,), g in t.group_by("label", maintain_order=True):
        m = {(r["variable"], r["horizon_h"]): r for r in g.iter_rows(named=True)}
        score = sum(1 - r["rmse"] / r["rmse_raw"] for r in m.values()) / len(m)
        cells = [f"{m[v, h]['mae']:.3f}" if v == "t2m" else f"{m[v, h]['mae']:.4f}" for v in UNITS for h in HORIZONS]
        lines.append(f"| {label} | {g['training_cutoff'][0][:10]} | " + " | ".join(cells) + f" | {score:.4f} |")
    return "MAE on the test year (°C for temperature, mm/h for precipitation); RMSE score = mean over the 8 outputs of 1 − RMSE / raw MEPS RMSE.\n\n" + "\n".join(lines) + "\n"


def _style(ax) -> None:
    ax.set_facecolor("white")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9)


def mae_by_horizon(t: pl.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    # raw MEPS once (from the final run, same rows), then every model
    raw = t.filter(pl.col("label") == t["label"][-1]).with_columns(label=pl.lit("raw MEPS"), mae=pl.col("mae_raw"))
    rows = pl.concat([raw, t.filter(pl.col("label") != "raw")], how="diagonal_relaxed")
    labels = list(dict.fromkeys(rows["label"]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=150)
    width = 0.8 / len(labels)
    for ax, var in zip(axes, UNITS, strict=True):
        for i, label in enumerate(labels):
            g = rows.filter((pl.col("label") == label) & (pl.col("variable") == var)).sort("horizon_h")
            x = [j + (i - (len(labels) - 1) / 2) * width for j in range(len(HORIZONS))]
            ax.bar(x, g["mae"], width * 0.9, color=SLOTS[i % len(SLOTS)], label=label, edgecolor="white", linewidth=1)
        ax.set_xticks(range(len(HORIZONS)), [f"+{h} h" for h in HORIZONS])
        ax.set_ylabel(f"MAE ({UNITS[var]})", color=INK_2)
        ax.set_title(NAMES[var], color=INK, loc="left", fontsize=11)
        _style(ax)
    axes[0].legend(frameon=False, fontsize=8, ncols=3, loc="upper left", labelcolor=INK)
    fig.suptitle("Test-year MAE by forecast horizon (lower is better)", color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def _spread(ys: list[float], gap: float) -> list[float]:
    """Label heights at least ``gap`` apart, as close as possible to ``ys`` (keeps their order)."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for a, b in itertools.pairwise(order):
        out[b] = max(out[b], out[a] + gap)
    return out


def station_week(pred: pl.DataFrame, path: Path, station: int, week: datetime, variable: str = "t2m", horizon: int = 1,
                 name: str | None = None) -> None:
    import matplotlib.pyplot as plt

    g = pred.filter(
        (pl.col("station_id") == station)
        & (pl.col("variable") == variable)
        & (pl.col("horizon_h") == horizon)
        & pl.col("target_time").is_between(week, week + timedelta(days=7), closed="left")
    ).sort("target_time")
    if not g.height:
        raise ValueError(f"no {variable} +{horizon} h predictions for station {station} in the week of {week:%Y-%m-%d}")
    fig, ax = plt.subplots(figsize=(11, 4), dpi=150)
    t = g["target_time"].to_list()
    if "lower" in g.columns:
        ax.fill_between(t, g["lower"], g["upper"], color=SLOTS[0], alpha=0.18, linewidth=0, label="90 % interval")
    series = [("observed", "observed", INK), ("forecast", "raw MEPS", SLOTS[1]), ("corrected", "corrected", SLOTS[0])]
    for col, label, color in series:
        ax.plot(t, g[col], color=color, linewidth=2 if col != "observed" else 1.5, label=label)
    # direct labels at the line ends, spread so they never overlap
    ends = [(label, g.filter(pl.col(col).is_not_null())[col][-1]) for col, label, _ in series]
    lo, hi = ax.get_ylim()
    for (label, _), y in zip(ends, _spread([y for _, y in ends], (hi - lo) * 0.06), strict=True):
        ax.annotate(label, (t[-1], y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
    ax.set_ylabel(f"{NAMES[variable]} ({UNITS[variable]})", color=INK_2)
    where = f"{name} ({station})" if name else f"Station {station}"
    ax.set_title(f"{where}, week of {week:%Y-%m-%d}: {NAMES[variable].lower()} +{horizon} h", color=INK, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8, ncols=4, loc="upper left", labelcolor=INK)
    _style(ax)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def station_map(pred: pl.DataFrame, stations: pl.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    known = pred.filter(pl.col("err").is_not_null() & pl.col("pred_err").is_not_null())
    imp = (
        known.group_by("station_id", "variable")
        .agg(improvement=100 * (1 - (pl.col("err") - pl.col("pred_err")).abs().mean() / pl.col("err").abs().mean()))
        .join(stations.select("station_id", "lat", "lon"), on="station_id")
    )
    cmap = LinearSegmentedColormap.from_list("worse_better", DIVERGING)
    fig, axes = plt.subplots(1, 2, figsize=(8, 7), dpi=150)
    for ax, var in zip(axes, UNITS, strict=True):
        g = imp.filter(pl.col("variable") == var)
        lim = max(1.0, float(g["improvement"].abs().max() or 1.0))
        sc = ax.scatter(g["lon"], g["lat"], c=g["improvement"], cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim),
                        s=40, edgecolors="white", linewidths=0.8)
        ax.set_aspect(1 / math.cos(math.radians(float(g["lat"].mean()))))  # degrees of longitude shrink with latitude
        ax.set_title(f"{NAMES[var]} (all horizons)", color=INK, loc="left", fontsize=11)
        ax.set_xlabel("longitude", color=INK_2)
        ax.set_ylabel("latitude", color=INK_2)
        _style(ax)
        ax.grid(color=GRID, linewidth=0.8)
        fig.colorbar(sc, ax=ax, shrink=0.7, label="MAE improvement over raw MEPS (%)")
    fig.suptitle("Per-station MAE improvement of the final model (blue = better, red = worse)", color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def report(
    selection: Path,
    final_run: Path,
    models_root: Path,
    out: Path | None = None,
    station: int | None = None,
    week: datetime | None = None,
    stations_path: Path = SMHI_DIR / "stations.parquet",
) -> Path:
    """Write the test table and figures; returns the output directory. ``station`` defaults to
    Stockholm (98230) when present, ``week`` to the first full week (Monday) of the test predictions."""
    import matplotlib

    matplotlib.use("Agg")
    out = out or selection.parent
    out.mkdir(parents=True, exist_ok=True)
    t = test_table(selection, final_run, models_root)
    t.write_parquet(out / "test_metrics.parquet")
    (out / "test_metrics.md").write_text(_markdown(t))
    mae_by_horizon(t, out / "mae_by_horizon.png")

    pred = pl.read_parquet(final_run / "predictions_test.parquet")
    ids = pred["station_id"].unique().sort()
    station = station or (98230 if 98230 in ids else int(ids[0]))
    if week is None:
        first = pred["target_time"].min()
        week = (first + timedelta(days=(7 - first.weekday()) % 7)).replace(hour=0, minute=0, second=0, microsecond=0)
    stations = pl.read_parquet(stations_path)
    names = dict(zip(stations["station_id"], stations["name"], strict=True)) if "name" in stations.columns else {}
    station_week(pred, out / "station_week.png", station, week, name=names.get(station))
    station_map(pred, stations, out / "station_map.png")
    return out
