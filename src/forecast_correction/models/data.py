"""Loading feature files and cutting them into the chronological splits (plan §6).

A split is chosen by ``issue_time``. Labels whose target time lies after the split's last issue hour
are nulled (``mask_labels_after``), so a model trained or tuned on a split never sees an outcome from
beyond it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from forecast_correction.config import DATA_DIR, PROJECT_ROOT
from forecast_correction.features.builder import LABELS, Features, mask_labels_after

FEATURES_DIR = DATA_DIR / "features"
EXAMPLE_STEM = PROJECT_ROOT / "examples" / "features" / "example"
SPLIT_NAMES = ("train", "val", "cal", "test")
H = timedelta(hours=1)


@dataclass(frozen=True)
class Splits:
    """Half-open issue-time ranges: train = [start, train_end), val = [train_end, val_end), ...

    ``start`` None means "from the first row". A split whose end is None is empty.
    """

    train_end: datetime
    val_end: datetime
    cal_end: datetime | None = None
    test_end: datetime | None = None
    start: datetime | None = None

    def bounds(self, name: str) -> tuple[datetime | None, datetime | None]:
        edges = [self.start, self.train_end, self.val_end, self.cal_end, self.test_end]
        i = SPLIT_NAMES.index(name)
        return edges[i], edges[i + 1]

    def to_json(self) -> dict[str, str | None]:
        return {k: (v.isoformat() if v else None) for k, v in asdict(self).items()}

    @classmethod
    def from_json(cls, d: dict[str, str | None]) -> Splits:
        return cls(**{k: (datetime.fromisoformat(v) if v else None) for k, v in d.items()})

    @classmethod
    def chronological(
        cls, first: datetime, last: datetime, fractions: Sequence[float] = (0.6, 0.2, 0.1, 0.1)
    ) -> Splits:
        """Pilot splits: consecutive blocks covering [first, last] in the given fractions (train, val,
        cal, test), aligned to whole days (whole hours for ranges under 10 days). Used when the data
        don't span the plan's years."""
        if abs(sum(fractions) - 1) > 1e-9 or len(fractions) != 4:
            raise ValueError("fractions must be four numbers summing to 1")
        end = last + H
        total = end - first
        edges, acc = [], 0.0
        for f in fractions[:-1]:
            acc += f
            edge = (first + total * acc).replace(minute=0, second=0, microsecond=0)
            if total >= timedelta(days=10):
                edge = edge.replace(hour=0)
            edges.append(max(edge, edges[-1] if edges else first + H))
        return cls(edges[0], edges[1], edges[2], end, start=first)


# Plan §6: train 2016 → 2023-11-22, validation, calibration and test 365 days each.
PLAN_SPLITS = Splits(
    train_end=datetime(2023, 11, 23, tzinfo=UTC),
    val_end=datetime(2024, 11, 23, tzinfo=UTC),
    cal_end=datetime(2025, 11, 23, tzinfo=UTC),
    test_end=datetime(2026, 11, 23, tzinfo=UTC),
)


def subset(f: Features, keep: np.ndarray | pl.Series) -> Features:
    """Rows where ``keep`` is True, keeping table and sequence aligned."""
    keep = np.asarray(keep, dtype=bool)
    return Features(f.table.filter(pl.Series(keep)), f.seq[keep])


def concat(parts: Sequence[Features]) -> Features:
    parts = [p for p in parts if p.table.height]
    if not parts:
        raise ValueError("no rows")
    return Features(pl.concat([p.table for p in parts], how="vertical_relaxed"), np.concatenate([p.seq for p in parts]))


def month_stems(first: str, last: str, features_dir: Path = FEATURES_DIR) -> list[Path]:
    """Stems of the monthly files ``YYYY-MM`` from ``first`` to ``last`` (inclusive) that exist."""
    m = datetime.strptime(first, "%Y-%m").replace(tzinfo=UTC)
    end = datetime.strptime(last, "%Y-%m").replace(tzinfo=UTC)
    stems = []
    while m <= end:
        stem = features_dir / f"{m:%Y-%m}"
        if Path(f"{stem}.parquet").exists():
            stems.append(stem)
        m = (m + timedelta(days=32)).replace(day=1)
    if not stems:
        raise FileNotFoundError(f"no feature files for {first} … {last} in {features_dir} (run `fc-features build`)")
    return stems


def load_features(stems: Sequence[Path], station_ids: Sequence[int] | None = None) -> Features:
    """Concatenate feature files, optionally keeping only some stations. Rows stay sorted by
    ``issue_time``, then ``station_id``."""
    parts = []
    for stem in stems:
        f = Features.load(Path(stem))
        if station_ids is not None:
            f = subset(f, f.table["station_id"].is_in(list(station_ids)).to_numpy())
        parts.append(f)
    return concat(parts)


def select(f: Features, splits: Splits, name: str, *, mask_labels: bool = True) -> Features:
    """The rows of split ``name``; labels past the split's last issue hour are nulled."""
    lo, hi = splits.bounds(name)
    if hi is None:
        return subset(f, np.zeros(f.table.height, bool))
    t = f.table["issue_time"]
    keep = t < hi
    if lo is not None:
        keep &= t >= lo
    out = subset(f, keep.to_numpy())
    if mask_labels and set(LABELS) <= set(out.table.columns):
        out = Features(mask_labels_after(out.table, hi - H), out.seq)
    return out


def describe(f: Features) -> dict[str, object]:
    """Row count, time range and labelled rows per label, for run records."""
    t = f.table
    if not t.height:
        return {"rows": 0}
    info: dict[str, object] = {
        "rows": t.height,
        "stations": t["station_id"].n_unique(),
        "first_issue_time": t["issue_time"].min().isoformat(),
        "last_issue_time": t["issue_time"].max().isoformat(),
    }
    if set(LABELS) <= set(t.columns):
        info["labelled"] = {c: int(t[c].is_not_null().sum()) for c in LABELS}
    return info
