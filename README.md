# weather-forecast-correction

**[Report](report/README.md):** what we did, the data, the method, the results and how to run the code.

## Data

Downloading the data, uploading it to Modal and what the files look like:
[src/forecast_correction/data/README.md](src/forecast_correction/data/README.md).

## Features

Point-in-time features and labels: [src/forecast_correction/features/README.md](src/forecast_correction/features/README.md).

## Models

Baselines, XGBoost, TabPFN, LSTM and Transformer, the shared training flow and `fc-train`:
[src/forecast_correction/models/README.md](src/forecast_correction/models/README.md).

## Dashboard

Station forecast page (FastAPI on Modal) that reads the hourly predictor's cache; commands in
[src/forecast_correction/modal_web.py](src/forecast_correction/modal_web.py), cache contract in
[src/forecast_correction/dashboard.py](src/forecast_correction/dashboard.py).

![Dashboard: station map and the issued forecast](docs/dashboard/overview.png)
