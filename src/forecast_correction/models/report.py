"""Test-year report of a model comparison (#12): one table with every model's training cutoff, and the
plan's three figures (§8). Reads ``metrics_test.parquet`` of every candidate and of the final
(refit, calibrated) run, and the final run's ``predictions_test.parquet``; writes next to
``model_selection.json`` unless ``out`` is given::

    test_metrics.parquet     every metric, per model x variable x horizon, with training cutoff
    test_metrics.md          MAE per horizon (precipitation also on wet hours) and the RMSE score, one row per model
    mae_by_horizon.png       MAE per horizon, every model (raw MEPS included), temperature and precipitation
    station_week.png         one station-week: observed, raw MEPS, corrected forecast with its 90 % interval
    station_week_precip.png  the same for precipitation, in that station's rainiest week with no missing observations
    station_map.png          per-station MAE improvement of the final model over raw MEPS

``yearly_updates_figure`` draws the fourth figure, yearly_updates.png, from ``fc-train yearly`` (#16).
"""

from __future__ import annotations

import itertools
import json
import logging
import math
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

from forecast_correction.config import SMHI_DIR
from forecast_correction.features.builder import HORIZONS
from forecast_correction.models.predictions import WET_MM

log = logging.getLogger(__name__)

# dataviz reference palette: categorical slots in fixed order (validated, light mode), text inks, diverging poles
SLOTS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2")
INK, INK_2, GRID = "#191919", "#666666", "#e5e5e5"
DIVERGING = ("#ec4647", "#efefef", "#257de0")  # worse (red), no change (gray), better (blue)
UNITS = {"t2m": "°C", "precip": "mm/h"}
NAMES = {"t2m": "Temperature", "precip": "Precipitation"}
# figure panels: (variable, wet hours only, title); most hours are dry, so precipitation is also shown on wet hours
PANELS = (("t2m", False, "Temperature"), ("precip", False, "Precipitation, all hours"),
          ("precip", True, f"Precipitation, wet hours (> {WET_MM} mm/h)"))


def _local(path: str, models_root: Path) -> Path:
    """A run path from ``model_selection.json``; written on Modal as /data/models/<model>/<run>.
    shortcut: falls back to models_root/<model>/<run> when the stored path does not exist here."""
    p = Path(path)
    return p if p.exists() else models_root / p.parent.name / p.name


def _runs(selection: Path, final_run: Path, models_root: Path) -> list[tuple[str, Path]]:
    sel = json.loads(selection.read_text())
    runs = [(name, _local(p, models_root)) for name, p in sel["candidates"].items()]
    return [*runs, (f"{sel['winner']} (refit, published)", final_run)]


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


def _fmt(x: float | None, digits: int) -> str:
    """A table cell; "–" when there is no value (no wet hours, no scored rows, raw RMSE 0)."""
    return f"{x:.{digits}f}" if x is not None and math.isfinite(x) else "–"


def _rmse_skill(r: dict) -> float | None:
    rmse, raw = r.get("rmse"), r.get("rmse_raw")
    return 1 - rmse / raw if rmse is not None and raw else None


def _markdown(t: pl.DataFrame) -> str:
    cols = [f"{NAMES[v]} +{h} h" for v in UNITS for h in HORIZONS] + [f"Precipitation, wet hours +{h} h" for h in HORIZONS]
    lines = [
        "| model | trained up to | " + " | ".join(cols) + " | RMSE score |",
        "|---|---|" + "---|" * (len(cols) + 1),
    ]
    for (label,), g in t.group_by("label", maintain_order=True):
        m = {(r["variable"], r["horizon_h"]): r for r in g.iter_rows(named=True)}
        skills = [_rmse_skill(m[o]) if o in m else None for o in ((v, h) for v in UNITS for h in HORIZONS)]
        # the selection rule's score needs every output; a missing or undefined one leaves it blank
        score = sum(skills) / len(skills) if all(s is not None for s in skills) else None
        cells = [_fmt(m.get((v, h), {}).get("mae"), 3 if v == "t2m" else 4) for v in UNITS for h in HORIZONS]
        cells += [_fmt(m.get(("precip", h), {}).get("mae_wet"), 3) for h in HORIZONS]
        lines.append(f"| {label} | {g['training_cutoff'][0][:10]} | " + " | ".join(cells) + f" | {_fmt(score, 4)} |")
    return ("MAE on the test year (°C for temperature, mm/h for precipitation). Wet hours: observed or raw MEPS "
            f"precipitation above {WET_MM} mm/h (the same hours for every model; most hours are dry, where MEPS's 0 is "
            "hard to beat). RMSE score = mean over the 8 outputs of 1 − RMSE / raw MEPS RMSE. – = no value (e.g. no "
            "wet hours).\n\n" + "\n".join(lines) + "\n")


def _style(ax) -> None:
    ax.set_facecolor("white")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9)


def mae_by_horizon(t: pl.DataFrame, path: Path, period: str = "test year") -> None:
    import matplotlib.pyplot as plt

    # raw MEPS once (from the final run, same rows), then every model
    raw = t.filter(pl.col("label") == t["label"][-1]).with_columns(
        label=pl.lit("raw MEPS"), mae=pl.col("mae_raw"), mae_wet=pl.col("mae_wet_raw")
    )
    rows = pl.concat([raw, t.filter(pl.col("label") != "raw")], how="diagonal_relaxed")
    labels = list(dict.fromkeys(rows["label"]))
    fig, axes = plt.subplots(1, len(PANELS), figsize=(15, 4), dpi=150)
    width = 0.8 / len(labels)
    for ax, (var, wet, title) in zip(axes, PANELS, strict=True):
        for i, label in enumerate(labels):
            g = rows.filter((pl.col("label") == label) & (pl.col("variable") == var)).sort("horizon_h")
            x = [j + (i - (len(labels) - 1) / 2) * width for j in range(len(HORIZONS))]
            ax.bar(x, g["mae_wet" if wet else "mae"], width * 0.9, color=SLOTS[i % len(SLOTS)], label=label, edgecolor="white", linewidth=1)
        ax.set_xticks(range(len(HORIZONS)), [f"+{h} h" for h in HORIZONS])
        ax.set_ylabel(f"MAE ({UNITS[var]})", color=INK_2)
        ax.set_title(title, color=INK, loc="left", fontsize=11)
        _style(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=8, ncols=len(labels),
               loc="lower center", labelcolor=INK)
    cutoffs = dict(zip(t["label"], t["training_cutoff"].str.slice(0, 10), strict=False))
    final = t["label"][-1]
    trained = ", ".join(sorted({v for k, v in cutoffs.items() if k != final}))
    fig.suptitle(
        f"Test-year MAE by forecast horizon (lower is better), {period}\n"
        f"candidates trained up to {trained}; {final} retrained up to {cutoffs[final]}",
        color=INK, x=0.01, ha="left", fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))  # room for the legend below the plots
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def yearly_updates_figure(
    mae: pl.DataFrame, path: Path, model: str = "the selected model", published: pl.DataFrame | None = None
) -> None:
    """Plan §6 checkpoint curve: test-year MAE per horizon against years of training data (``yearly_mae.parquet``);
    raw MEPS (the same hours for every checkpoint) dashed. ``published``: test metrics of the published model
    (retrained from scratch to the last cutoff), drawn as a star at the last checkpoint."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, len(PANELS), figsize=(15, 4), dpi=150)
    for ax, (variable, wet, title) in zip(axes, PANELS, strict=True):
        metric = "mae_wet" if wet else "mae"

        for slot, horizon in enumerate(HORIZONS):
            horizon_rows = mae.filter((pl.col("variable") == variable) & (pl.col("horizon_h") == horizon)).sort("years")
            ax.plot(horizon_rows["years"], horizon_rows[metric], color=SLOTS[slot], marker="o", markersize=4,
                    label=f"+{horizon} h")
            ax.axhline(horizon_rows[f"{metric}_raw"][-1], color=SLOTS[slot], linestyle="--", linewidth=0.8, alpha=0.6)

            published_rows = None
            if published is not None:
                published_rows = published.filter((pl.col("variable") == variable) & (pl.col("horizon_h") == horizon))
            if published_rows is not None and published_rows.height:
                # beside the last checkpoint, not on top of it
                ax.plot(horizon_rows["years"][-1] + 0.25, published_rows[metric][0], color=SLOTS[slot], marker="*",
                        markersize=11, markeredgecolor="white", linestyle="none")

        ax.set_xlabel("years of training data", color=INK_2)
        ax.set_ylabel(f"MAE ({UNITS[variable]})", color=INK_2)
        ax.set_title(title, color=INK, loc="left", fontsize=11)
        _style(ax)

    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([], [], color=INK_2, linestyle="--", linewidth=0.8))
    labels.append("raw MEPS")
    if published is not None:
        handles.append(Line2D([], [], color=INK_2, marker="*", markersize=11, linestyle="none"))
        labels.append("published model (retrained from scratch)")
    fig.legend(handles, labels, frameon=False, fontsize=8, ncols=len(labels), loc="lower center", labelcolor=INK)
    fig.suptitle(
        f"Test-year MAE of {model} after each yearly update (lower is better)\n"
        f"training cutoffs {mae['cutoff'].min()[:10]} … {mae['cutoff'].max()[:10]}",
        color=INK, x=0.01, ha="left", fontsize=11,
    )

    fig.tight_layout(rect=(0, 0.06, 1, 1))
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
                 name: str | None = None, model: str = "corrected") -> None:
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
    series = [("observed", "observed", INK), ("forecast", "raw MEPS", SLOTS[1]), ("corrected", model, SLOTS[0])]
    for col, label, color in series:
        ax.plot(t, g[col], color=color, linewidth=2 if col != "observed" else 1.5, label=label)
    # direct labels at the line ends, spread so they never overlap; a line with no value that week
    # (station outage, or no prediction for this station) has no label
    ends = []
    for col, label, _ in series:
        last = g.filter(pl.col(col).is_not_null() & pl.col(col).is_not_nan()).tail(1)
        if last.height:  # labelled where the line ends, which is earlier when the series stops early
            ends.append((label, last["target_time"][0], last[col][0]))
    lo, hi = ax.get_ylim()
    for (label, x, _), y in zip(ends, _spread([y for *_, y in ends], (hi - lo) * 0.06), strict=True):
        ax.annotate(label, (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
    ax.set_ylabel(f"{NAMES[variable]} ({UNITS[variable]})", color=INK_2)
    where = f"{name} ({station})" if name else f"Station {station}"
    ax.set_title(f"{model} vs raw MEPS: {where}, week of {week:%Y-%m-%d}, {NAMES[variable].lower()} +{horizon} h",
                 color=INK, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8, ncols=4, loc="upper left", labelcolor=INK)
    _style(ax)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def station_map(pred: pl.DataFrame, stations: pl.DataFrame, path: Path, model: str = "the final model",
                period: str = "test year") -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    known = pred.filter(pl.col("err").is_not_null() & pl.col("pred_err").is_not_null())
    wet = (pl.col("observed") > WET_MM) | (pl.col("forecast") > WET_MM)  # as in metrics()

    def improvement(rows: pl.Expr) -> pl.Expr:
        resid, err = (pl.col("err") - pl.col("pred_err")).abs().filter(rows), pl.col("err").abs().filter(rows)
        return 100 * (1 - resid.mean() / err.mean())

    imp = (
        known.group_by("station_id", "variable")
        .agg(all=improvement(pl.lit(True)), wet=improvement(wet))
        .join(stations.select("station_id", "lat", "lon"), on="station_id")
        .sort("station_id")  # fixed drawing order, so the PNG only changes when the data do
    )
    cmap = LinearSegmentedColormap.from_list("worse_better", DIVERGING)
    fig, axes = plt.subplots(1, len(PANELS), figsize=(12, 7), dpi=150)
    for ax, (var, wet_only, title) in zip(axes, PANELS, strict=True):
        g = imp.filter(pl.col("variable") == var).rename({"wet" if wet_only else "all": "improvement"})
        g = g.filter(pl.col("improvement").is_not_null() & pl.col("improvement").is_finite())
        if g.is_empty():  # e.g. no wet hours, or no predictions of this variable
            ax.set_title(f"{title},\nall horizons", color=INK, loc="left", fontsize=11)
            ax.text(0.5, 0.5, "no data", ha="center", va="center", color=INK_2, transform=ax.transAxes)
            ax.set_axis_off()
            continue
        lim = max(1.0, float(g["improvement"].abs().max() or 1.0))
        sc = ax.scatter(g["lon"], g["lat"], c=g["improvement"], cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim),
                        s=40, edgecolors="white", linewidths=0.8)
        ax.set_aspect(1 / math.cos(math.radians(float(g["lat"].mean()))))  # degrees of longitude shrink with latitude
        ax.set_title(f"{title},\nall horizons", color=INK, loc="left", fontsize=11)
        ax.set_xlabel("longitude", color=INK_2)
        ax.set_ylabel("latitude", color=INK_2)
        _style(ax)
        ax.grid(color=GRID, linewidth=0.8)
        fig.colorbar(sc, ax=ax, shrink=0.7, label="MAE improvement over raw MEPS (%)")
    fig.suptitle(f"Per-station MAE improvement of {model} over raw MEPS\n{period} (blue = better, red = worse)",
                 color=INK, x=0.01, ha="left", fontsize=11)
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
    Stockholm (98230) when present, ``week`` to the first full week (Monday) of the test predictions. The
    precipitation station-week shows the same station's week with the most wet hours among the weeks
    with an observation every hour (SMHI's rain gauges miss ~4 % of hours)."""
    import matplotlib

    matplotlib.use("Agg")
    out = out or selection.parent
    out.mkdir(parents=True, exist_ok=True)
    t = test_table(selection, final_run, models_root)
    t.write_parquet(out / "test_metrics.parquet")
    (out / "test_metrics.md").write_text(_markdown(t))
    pred = pl.read_parquet(final_run / "predictions_test.parquet")
    period = f"{pred['issue_time'].min():%Y-%m-%d} → {pred['issue_time'].max():%Y-%m-%d}"
    mae_by_horizon(t, out / "mae_by_horizon.png", period)

    ids = pred["station_id"].unique().sort()
    station = station or (98230 if 98230 in ids else int(ids[0]))
    if week is None:
        first = pred["target_time"].min()
        week = (first + timedelta(days=(7 - first.weekday()) % 7)).replace(hour=0, minute=0, second=0, microsecond=0)
    stations = pl.read_parquet(stations_path)
    names = dict(zip(stations["station_id"], stations["name"], strict=True)) if "name" in stations.columns else {}
    final = t["label"][-1]
    station_week(pred, out / "station_week.png", station, week, name=names.get(station), model=final)
    rain = pred.filter(
        (pl.col("station_id") == station) & (pl.col("variable") == "precip") & (pl.col("horizon_h") == 1)
        & (pl.col("target_time") >= week)  # full weeks only
    )
    if rain.is_empty():
        log.warning("no +1 h precipitation rows for station %s from %s: no precipitation station-week figure", station, f"{week:%Y-%m-%d}")
    else:
        wettest = (
            rain.group_by(pl.col("target_time").dt.truncate("1w").alias("week"))  # weeks start on Monday
            .agg(complete=pl.col("observed").is_not_null().sum() == 7 * 24, wet=(pl.col("observed") > WET_MM).sum())
            .sort("complete", "wet", "week", descending=[True, True, False])["week"][0]  # no gaps in the observed line
        )
        station_week(pred, out / "station_week_precip.png", station, wettest, "precip", name=names.get(station), model=final)
    station_map(pred, stations, out / "station_map.png", model=final, period=period)
    return out
