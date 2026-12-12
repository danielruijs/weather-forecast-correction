"""Tests of the WN2 extension that need JAX, xarray and ``weathernext`` (#17). They run in their own
environment (Python 3.12, ``src/forecast_correction/wn2/requirements.txt``); in the project environment
this directory is skipped. See ``src/forecast_correction/wn2/README.md``:

    PYTHONPATH=src .venv-wn2/bin/python -m pytest tests/wn2 --confcutdir=tests/wn2

Downloads (once, to ``data/wn2/cache/`` or ``$WN2_CACHE``): DeepMind's 1° sample input (80 MB) and the
Mini_<2023 weights (227 MB), both public.
"""

import os
import urllib.request
from pathlib import Path

import pytest

try:
    import jax  # noqa: F401
    import weathernext  # noqa: F401
    import xarray  # noqa: F401
    import zarr  # noqa: F401
except ImportError:
    collect_ignore_glob = ["test_*.py"]  # not the WN2 environment

CACHE = Path(os.environ.get("WN2_CACHE", Path(__file__).resolve().parents[2] / "data" / "wn2" / "cache"))  # = fakes.CACHE

SAMPLE_URL = ("https://storage.googleapis.com/dm_graphcast/weathernext2/dataset/"
              "source-hres_forecast_init-2024-10-07%2000%3A00%3A00_res-1.0_levels-13_steps-01.nc")


@pytest.fixture(scope="session")
def sample():
    import xarray as xr

    path = CACHE / "sample_1p0_steps01.nc"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(SAMPLE_URL, path)
    return xr.load_dataset(path, engine="h5netcdf")


@pytest.fixture(scope="session")
def stores(sample, tmp_path_factory):
    from . import fakes

    root = tmp_path_factory.mktemp("stores")
    paths = {name: str(root / f"{name}.zarr") for name in ("arco", "arco_quarter", "wb2", "wb2_shifted", "wb2_descending", "hres")}
    fakes.write_arco(sample, paths["arco"])
    fakes.write_arco_quarter(sample, paths["arco_quarter"])
    fakes.write_wb2(sample, paths["wb2"])
    fakes.write_wb2(sample, paths["wb2_shifted"], lon_shift=0.5)
    fakes.write_wb2(sample, paths["wb2_descending"], descending=True)
    fakes.write_hres(sample, paths["hres"])
    return paths


@pytest.fixture(scope="session")
def mini():
    from forecast_correction.wn2 import DEFAULT_SPLIT, model

    return model.Mini(DEFAULT_SPLIT, cache_dir=CACHE)


@pytest.fixture(scope="session")
def task():
    """The Mini task config (variables, levels, input duration), without loading the weights."""
    from weathernext.utils import fiddle_config_io

    from forecast_correction.wn2.model import CONFIG_NAME

    return fiddle_config_io.get_fiddle_config_by_name(CONFIG_NAME).task


@pytest.fixture(scope="session")
def target_only(task):
    return tuple(v for v in task.target_variables if v not in task.input_variables)
