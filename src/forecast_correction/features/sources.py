"""Raw records for the feature builder, read from data/raw."""

import math
from dataclasses import dataclass
from datetime import datetime

import polars as pl

from forecast_correction.config import SMHI_DIR
from forecast_correction.data import meps, smhi

OBS_VARS = ("t2m", "precip", "rh", "mslp", "wind_u", "wind_v")


@dataclass
class Sources:
    """The raw records the builder may use. ``build`` ignores whatever was not yet available at an
    issue time, so passing more data than needed never changes the features."""

    obs: pl.DataFrame  # station_id, time, *OBS_VARS; one row per station and hour with any value
    meps: pl.DataFrame  # MEPS run rows as on disk
    positions: pl.DataFrame  # station_positions.parquet
    grids: pl.DataFrame  # grid, station_id, cell_elevation


def wind_uv(speed: pl.Expr, direction: pl.Expr) -> tuple[pl.Expr, pl.Expr]:
    """SMHI speed and direction the wind comes *from* -> u (east), v (north), as in MEPS.
    Direction 0 means calm (360 is north), so calm is (0, 0)."""
    calm = (speed == 0) | (direction == 0)
    rad = direction * (math.pi / 180)
    u = pl.when(calm).then(0.0).otherwise(-speed * rad.sin())
    v = pl.when(calm).then(0.0).otherwise(-speed * rad.cos())
    return u.cast(pl.Float32).alias("wind_u"), v.cast(pl.Float32).alias("wind_v")


def load_observations(start: datetime, end: datetime) -> pl.DataFrame:
    """Hourly observations in [start, end], one column per variable."""
    params = ("t2m", "precip", "rh", "mslp", "wind_speed", "wind_dir")
    frames = [
        smhi.load_observations(p)
        .filter(pl.col("time").is_between(start, end))
        .select("station_id", "time", pl.col("value").alias(p))
        .collect()
        for p in params
    ]
    wide = frames[0]
    for f in frames[1:]:
        wide = wide.join(f, on=["station_id", "time"], how="full", coalesce=True)
    return wide.with_columns(*wind_uv(pl.col("wind_speed"), pl.col("wind_dir"))).select("station_id", "time", *OBS_VARS)


def load_meps(start: datetime, end: datetime) -> pl.DataFrame:
    """All runs on disk with run_time in [start, end]."""
    first = start + (meps.FIRST_RUN - start) % meps.RUN_INTERVAL  # round up to a run time
    runs = pl.datetime_range(first, end, meps.RUN_INTERVAL, eager=True, time_zone="UTC")
    files = [p for r in runs if (p := meps.run_path(r)).exists()]
    if not files:
        raise FileNotFoundError(f"no MEPS runs on disk between {start} and {end}")
    return pl.read_parquet(files)


def load_grids() -> pl.DataFrame:
    return pl.concat(
        pl.read_parquet(p, columns=["station_id", "cell_elevation"]).with_columns(grid=pl.lit(p.stem))
        for p in sorted(meps.GRIDS_DIR.glob("*.parquet"))
    )


def load_positions() -> pl.DataFrame:
    return pl.read_parquet(SMHI_DIR / "station_positions.parquet")
