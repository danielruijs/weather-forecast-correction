"""WeatherNext 2 head extension (#17); see README.md. ``grid`` and ``feasibility``'s report logic are
numpy only; ``era5`` and ``model`` need the JAX environment (``requirements.txt``), so nothing heavy is
imported here."""

from datetime import UTC, datetime

# WeatherNextCyclones_Mini_<2023: trained on data through 2022, inside our training period (→ 2023-11-22),
# so the frozen backbone has seen nothing of the validation, calibration or test years. Mini_<2024
# (through 2023) overlaps the first five weeks of validation.
DEFAULT_SPLIT = "2023"

# public stores on Google Cloud (see era5.py)
ARCO = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
WB2_1DEG = "gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-360x181_equiangular_with_poles_conservative.zarr"
HRES_T0 = "gs://weatherbench2/datasets/hres_t0/2016-2022-6h-1440x721.zarr"
WB2_END = datetime(2023, 1, 10, 18, tzinfo=UTC)  # last time in WeatherBench2's 1° ERA5
HRES_END = datetime(2023, 1, 10, 18, tzinfo=UTC)  # last time in WeatherBench2's HRES analysis
