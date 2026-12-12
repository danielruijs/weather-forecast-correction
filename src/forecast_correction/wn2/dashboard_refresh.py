"""Daily rewrite of the WN2 dashboard entries (#17): standard library only, so it runs in a slim image.

Modal Dict entries expire after 7 days without reads or writes, and the hourly predictor rewrites only its own keys;
``modal_wn2::refresh_dashboard`` calls ``refresh`` daily with the entries ``modal_train::wn2_dashboard`` saved.
"""

import json
from pathlib import Path


def refresh(path: Path, cache) -> int:
    """Write the saved entries (``dashboard_entries.build_entries``' output as JSON) into ``cache`` again; 0 if there
    are none."""
    if not path.exists():
        return 0
    entries = json.loads(path.read_text())
    if "wn2" not in entries:
        raise ValueError(f"{path} has no 'wn2' entry; not the WN2 dashboard entries")
    cache.update(entries)
    return len(entries)
