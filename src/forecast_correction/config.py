"""Data paths and the code version."""

import os
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Override with FC_DATA_DIR, e.g. to point at a Modal volume later.
DATA_DIR = Path(os.environ.get("FC_DATA_DIR", PROJECT_ROOT / "data"))
# Override with FC_RAW_DIR when the raw data is mounted elsewhere (Modal training reads it from its own volume).
RAW_DIR = Path(os.environ.get("FC_RAW_DIR", DATA_DIR / "raw"))
SMHI_DIR = RAW_DIR / "smhi"
MEPS_DIR = RAW_DIR / "meps"
# Override with FC_MODELS_DIR when the runs are mounted elsewhere (the hourly predictor reads them from the training volume).
MODELS_DIR = Path(os.environ.get("FC_MODELS_DIR", DATA_DIR / "models"))
# Issued forecasts and their observations (#13); FC_PREDICTIONS_DIR points at the predictions volume on Modal.
PREDICTIONS_DIR = Path(os.environ.get("FC_PREDICTIONS_DIR", DATA_DIR / "predictions"))
DICT_NAME = "forecast-correction-dashboard"  # Modal Dict the predictor writes and the dashboard reads

# files whose uncommitted changes change what a run does (data/ outputs are tracked too, but are results)
CODE_PATHS = ("src", "pyproject.toml", "uv.lock")


def git_commit(root: Path = PROJECT_ROOT) -> str | None:
    """The code version for run records: the short commit, ``FC_GIT_COMMIT`` when set (a Modal container
    has no git repository), plus ``-dirty`` when code under ``CODE_PATHS`` has uncommitted changes or
    new files not ignored by git, since those are what runs (Modal uploads the working tree). None
    outside a git checkout."""
    if os.environ.get("FC_GIT_COMMIT"):
        return os.environ["FC_GIT_COMMIT"]
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True, check=True)
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=normal", "--", *CODE_PATHS],
            cwd=root, capture_output=True, text=True, check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return head.stdout.strip() + ("-dirty" if status.stdout.strip() else "")
