# Correcting weather forecasts at Swedish weather stations

## What we did

Weather forecasts are often wrong in predictable ways: a station in a valley is colder than its forecast cell
on clear nights, and a front arrives an hour earlier than forecast. We trained models that predict the error of
an operational forecast, **observed − forecast**, for air temperature (°C) and precipitation (mm/h), 1, 6, 12 and
24 hours ahead. Adding the predicted error to the forecast gives a corrected forecast, and each correction comes with
a 90 % prediction interval.

The system runs live on Modal. Every hour it downloads the newest observations and forecasts, issues corrected
forecasts for 142 stations, archives them, and checks them against the observations once those arrive. A web
dashboard shows the forecasts and how well they did. The model is retrained every month.

## Data

- **Observations (ground truth and inputs):** hourly air temperature and precipitation from SMHI's open data API,
  for the 142 stations that report both (55.4–68.7 °N). Where a station has them, humidity, sea-level pressure and
  wind are also inputs.
- **Forecasts:** MEPS (MetCoOp), the 2.5 km model SMHI uses operationally, from MET Norway's THREDDS archive. Runs
  start at 00, 06, 12 and 18 UTC with hourly steps. We download one Sweden-sized box per run and cut out each
  station's grid cell. Variables: temperature, precipitation, humidity, pressure, wind, cloud cover, solar radiation.
- **Period:** 2016-11 (start of the MEPS archive) to 2026-11. That is about 10 million samples per output, one per
  station and hour.

Each sample is built **as a live system would see it** at issue time *t*. It uses only the newest MEPS run already
published at *t* (about 2.5 h after its start), and only observations up to *t*. So the +1 h forecast is often 4–9 h
old. Inputs are:
- MEPS at each target hour (±1 h);
- how wrong the current run is right now;
- the past 24 h of observations;
- station position and elevation;
- time of day and year.

The tabular models get about 220 columns. The sequence models get the 24 h history as a sequence plus the remaining
columns.

## Method

**Splits** (chronological, by issue time): train 2016-11 → 2023-11-22, then 365 days each of validation, calibration
and test (test: 2025-11-23 → 2026-11-22). Labels whose target lies past a split's end are hidden while training on
that split.

**Models:**

| model | how it works |
|---|---|
| raw MEPS | the forecast itself: predicts error 0 |
| rolling bias | the station's mean error at that hour and horizon over the last 30 days |
| XGBoost | one gradient-boosted regressor per output, tuned on validation (GPU) |
| LSTM | recurrent encoder over the 24 h history + MLP over the other features, all 8 outputs at once |
| Transformer | the same, with a Transformer encoder |

TabPFN (a pretrained tabular model) was benchmarked but not trained. One station × output took 170 s on an L40S,
which scales to about 54 GPU hours for the comparison alone.

**Selection rule**, fixed before any test result was seen: the mean RMSE skill (1 − RMSE / raw MEPS RMSE) over the
8 outputs on the validation year, scored on hours every model predicts. RMSE rather than MAE because most hours are
dry, and MAE would reward never forecasting rain. The winner was refit on train + validation.

**Intervals:** split conformal prediction. On the calibration year, the 90 % quantile of |actual − predicted error|
gives one half-width per output. The interval is the corrected forecast ± that width.

**Continuous training:** an offline experiment measured how each extra year of data helps. Live, the model is
retrained every month (below).

## Results

**The Transformer won the validation ranking** (RMSE skill 0.247; LSTM 0.246, XGBoost 0.217, rolling bias 0.009). Its
refit was then calibrated and put live.

![Test-year MAE by horizon for every model](../data/models/comparison/20261206T182532Z/mae_by_horizon.png)

On the test year (`test_metrics.md` next to the figures has every number):

- **Temperature:** the +1 h error is almost halved (MAE 1.17 → 0.63 °C), and +24 h improves 19 % (1.43 → 1.16 °C).
  XGBoost has a slightly lower temperature MAE, but the Transformer ranks first on RMSE skill overall.
- **Precipitation:** on wet hours (observed or forecast > 0.1 mm/h, 13 % of hours), MAE is 20–27 % lower than MEPS
  at every horizon. Over all hours it barely changes. On dry hours the model often predicts a few hundredths of a
  mm of drizzle where MEPS correctly says 0.
- **Intervals:** coverage is 89–91 % per output. Widths are about ±1.4 °C at +1 h and ±2.5 °C at +24 h. Precipitation
  intervals (±0.15–0.18 mm/h) are sized by the dry hours: on wet hours only 31–35 % of observations fall inside.

![Per-station MAE improvement over raw MEPS](../data/models/comparison/20261206T182532Z/station_map.png)

Temperature improves at every station, by 15–45 %. For precipitation, every station improves on wet hours. Over all
hours, many southern stations are worse than MEPS because of the drizzle.

![One week at Stockholm: observed, MEPS and corrected temperature with the 90 % interval](../data/models/comparison/20261206T182532Z/station_week.png)

**More data helps temperature, and retraining from scratch beats updating.** Eight yearly checkpoints were trained
in time order. After the first, each one starts from the previous model and trains only on the new year. All eight were scored on the
same test year. Temperature MAE falls 3.5–6 % from 1 to 8 years of data, while precipitation stays flat. The model
retrained from scratch on all 8 years (stars) is another 5–6 % better on temperature than the last checkpoint.

![Test-year MAE after each yearly update](../data/models/comparison/20261206T182532Z/yearly_updates.png)

**Live operation.** The monthly retraining therefore trains from scratch. On the 1st of each month it trains on all
data up to a year earlier and calibrates the intervals on the last year. The new model goes live only once it is
complete. The December 2026 retrain (11.3M rows, 22 min on one GPU) had a temperature MAE of 0.64 / 0.92 / 1.04 /
1.16 °C on its calibration year, in line with the previous model.

![Dashboard: map of corrected temperatures and a station's forecast](../docs/dashboard/overview.png)

**Extension: WeatherNext 2.** We ran Google DeepMind's pretrained WeatherNext 2 (Mini) model on ERA5 reanalysis. We
fed its internal representation of the large-scale weather near each station into the Transformer as an extra input.
Using all 512 numbers overfit (−0.005 skill). The 16 leading principal components helped a little (+0.0005 to +0.002
on validation and test, about the size of the seed-to-seed spread). Most of the skill is already in the station's own
features. Details: [`src/forecast_correction/wn2/README.md`](../src/forecast_correction/wn2/README.md).

**Limitations:**
- **Precipitation drizzle:** the model forecasts small amounts of rain on dry hours. Setting tiny amounts to 0 would
  likely fix most of it.
- **Interval widths:** there is one width per output, so they miss most rain, and temperature coverage varies by
  station (78–99 %) and season.
- **Unchecked observations:** the end of the test year uses SMHI observations that have not been quality-checked yet.

## Running the code

Python 3.14 with [uv](https://docs.astral.sh/uv/). Modal for full-data runs and the live system.

```bash
uv sync
uv run pytest                                            # tests; add -m fit to also train small models

# data (once, locally: MEPS takes ~2 days), then upload to Modal
uv run fc-data stations && uv run fc-data obs && uv run fc-data meps
uv run modal volume put forecast-correction-raw data/raw raw

# features and training on Modal
uv run modal run -m forecast_correction.modal_train::build_features --start 2016-11 --end 2026-11
uv run modal run --detach -m forecast_correction.modal_train::train_gpu --args "fit transformer --months 2016-11:2024-11"
#   ... one fit per model, then: compare → refit → calibrate → predict --split test → report
#   (full sequence in src/forecast_correction/models/README.md)

# live system: hourly update + forecasts, monthly retraining, dashboard
uv run modal deploy -m forecast_correction.modal_app
uv run modal deploy -m forecast_correction.modal_train
uv run modal deploy -m forecast_correction.modal_web
```

To try it without Modal, every step also runs locally on a small subset. For example,
`uv run fc-train fit xgboost --months 2025-03:2025-06 --stations 98230,188790` fits XGBoost on two stations and four
months. Each part has its own README: [data](../src/forecast_correction/data/README.md),
[features](../src/forecast_correction/features/README.md), [models](../src/forecast_correction/models/README.md).
