"""Build feature files from data/raw.

uv run fc-features build --start 2025-05 --end 2025-06   # whole months, one file pair each
uv run fc-features example                                      # the small committed example
"""

import argparse
import logging
import time
from datetime import UTC, datetime, timedelta

from forecast_correction.config import DATA_DIR, PROJECT_ROOT
from forecast_correction.features.builder import build_range

log = logging.getLogger(__name__)

FEATURES_DIR = DATA_DIR / "features"
EXAMPLE_DIR = PROJECT_ROOT / "examples" / "features"
EXAMPLE_STATIONS = (98230, 188790)  # Stockholm (no wind), Abisko (all variables)
EXAMPLE_DAY = datetime(2025, 5, 14, tzinfo=UTC)


def _month(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m").replace(tzinfo=UTC)


def build_months(first: datetime, last: datetime) -> None:
    month = first
    while month <= last:
        nxt = (month + timedelta(days=32)).replace(day=1)
        t0 = time.time()
        f = build_range(month, nxt - timedelta(hours=1))
        name = f"{month:%Y-%m}"
        f.save(FEATURES_DIR / name)
        log.info("%s: %d rows in %.0f s", name, f.table.height, time.time() - t0)
        month = nxt


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="fc-features", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build", help="features + labels for every station and hour, monthly files in data/features/")
    p.add_argument("--start", type=_month, required=True, help="first month, YYYY-MM")
    p.add_argument("--end", type=_month, required=True, help="last month, YYYY-MM (inclusive)")
    sub.add_parser("example", help=f"write {EXAMPLE_DIR.relative_to(PROJECT_ROOT)}")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.cmd == "build":
        build_months(args.start, args.end)
    else:
        f = build_range(EXAMPLE_DAY, EXAMPLE_DAY + timedelta(hours=23), EXAMPLE_STATIONS)
        f.save(EXAMPLE_DIR / "example")
        f.table.write_csv(EXAMPLE_DIR / "example.csv")
        log.info("wrote %s (%d rows)", EXAMPLE_DIR, f.table.height)


if __name__ == "__main__":
    main()
