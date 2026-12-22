# Correcting weather forecasts at Swedish weather stations

Weather forecasts often make the same mistakes again and again. For example, they can be too warm for a station in
a valley on clear nights, or bring rain an hour too late. We predict the error of an operational forecast,
**observed − forecast**, for temperature (°C) and precipitation (mm/h), 1, 6, 12 and 24 h ahead. Adding the
predicted error to the forecast gives a corrected forecast, and each correction comes with a 90 % interval. The
system runs live on Modal for 142 stations:

```mermaid
flowchart LR
    smhi["SMHI observations"] --> update
    meps["MEPS forecasts"] --> update
    update["hourly update"] --> raw[("raw data")]
    raw --> features["features"] --> retrain["monthly retrain<br/>+ calibration"] --> models[("published models")]
    raw --> predict["hourly forecast"]
    models --> predict --> archive[("issued forecasts,<br/>checked against observations")] --> web["dashboard"]
```

## Data

| Source | What | Used as |
|---|---|---|
| SMHI open data | hourly temperature and precipitation at the 142 stations across Sweden that report both, plus humidity, pressure and wind where available | ground truth and inputs |
| MEPS (MetCoOp, via MET Norway) | SMHI's operational forecast model, on a 2.5 km grid. Runs start at 00/06/12/18 UTC with hourly steps. We use the grid cell each station is in | the forecast to correct |

The data run from 2016-11 (the start of the MEPS archive) to 2026-11. One sample is one station at one hour *t*, which
gives about 12 million samples (142 stations × 10 years of hours).

- **Input:** what was known at *t*. MEPS at each target hour, how far MEPS is off at *t*, the past 24 h of
  observations, station position and elevation, and time of day and year. That is about 220 columns. The sequence
  models read the 24 h of observations as a sequence.
- **Output:** how wrong MEPS turned out to be (observed − forecast) for temperature and precipitation, 1, 6, 12 and
  24 h after *t*.

A live system only has forecasts that are already published, so the samples only use those too. At 14:00, for
example, the newest published run is from 06:00.

```
t = 14:00   run 06:00 ── published ~08:30 ✓  newest available: used
            run 12:00 ── published ~14:30 ✗  not out yet
            observations up to 14:00 ✓       → the "+1 h" forecast is 9 h old, the observations 1 h
```

So "+1 h" means one hour after *t*, not MEPS's 1-hour-ahead forecast. It is compared against the newest published MEPS run,
which is then forecasting 4–9 h ahead (27–32 h ahead for "+24 h"). That is part of why the gain is largest at +1 h,
but the comparison is still fair. In practice, it is the best MEPS forecast anyone could have at *t*, and the model only uses
data that was also available then.

## Method

The data is split by time into four parts, and each part is used for one step.

```mermaid
flowchart LR
    train["1 · Train<br/>2016-11 → 2023-11<br/>fit every model"] --> val["2 · Validation<br/>2023-11 → 2024-11<br/>pick the best"]
    val --> cal["3 · Calibration<br/>2024-11 → 2025-11<br/>set the 90 % intervals"] --> test["4 · Test<br/>2025-11 → 2026-11<br/>final score"]
```

1. **Train: fit every model.**
   - **Rolling bias:** the station's average error over the last 30 days, at the same time of day and the same
     number of hours ahead.
   - **Last error:** MEPS's temperature error at the latest observation, used for every hour ahead. It does not correct
     precipitation, because rain starts and stops.
   - **XGBoost:** shared by all stations, with a separate model for each output (2 variables × 4 hours ahead, so 8
     models).
   - **LSTM and Transformer:** shared by all stations, predicting all outputs at once. Each reads the
     24 h of observations as a sequence and combines that with the other inputs.
   - **TabPFN** (a pretrained model) was also tested, but dropped as too slow and expensive for live prediction, as
     it rereads its training rows every time it predicts. It can read at most 1 million rows at once, and gets slower
     the more it reads, so each station and output got its own set (1,136 in total). Each hourly forecast would then
     take about 9 GPU hours, and the model comparison about 54.
2. **Validation: pick the best.** The winner is the model that lowers RMSE the most compared with raw MEPS, averaged
   over all outputs. We call this the skill: 0 is no better than MEPS, 0.25 is 25 % lower RMSE. RMSE rather than MAE,
   because most hours are dry, and MAE would reward never forecasting rain. The rule was fixed before the test year
   was looked at. The results below are still given as MAE, because it reads directly as the typical error in °C or
   mm/h. The winner is then retrained on Train + Validation, so it also learns from the newest year.
3. **Calibration: set the 90 % intervals** (split conformal prediction). The winner predicts the calibration year,
   which it never trained on. For each output, the interval is made just wide enough that 90 % of the actual values
   there fall inside it.
4. **Test: final score.** Every model is scored once on the last year, which played no part in choosing the model or its hyperparameters.

## Results

**The Transformer won on validation** (skill 0.247, against LSTM 0.246, XGBoost 0.217, last error 0.028 and rolling bias 0.009).

![Test-year MAE for every model, by how far ahead](data/models/comparison/20261206T182532Z/mae_by_horizon.png)

- **Temperature:** the error is almost halved at +1 h (MAE 1.17 → 0.63 °C) and 19 % lower at +24 h, at every station (15–45 %, map below).
- **How much is just the latest reading?** At +1 h, about 80 % of the gain, as the last error alone shows. That fades
  quickly: from +6 h, the last error is worse than raw MEPS, while the model is still clearly better.
- **Precipitation:** 20–27 % better on wet hours (> 0.1 mm/h, 13 % of hours). Over all hours it barely changes,
  because the model adds small amounts of drizzle on dry hours where MEPS correctly says 0.
- **Intervals:** as intended, about 90 % of actual values fall inside, for temperature and precipitation alike.
  Temperature intervals are about ±1.4 °C at +1 h, widening to ±2.5 °C at +24 h. Precipitation intervals (±0.15–0.18
  mm/h) only reach 90 % thanks to the many dry hours. When it rains they are too narrow, and only about a third of the
  actual values fall inside.

![Per-station MAE improvement over raw MEPS](data/models/comparison/20261206T182532Z/station_map.png)

![One week at Stockholm: observed, MEPS and corrected temperature with the 90 % interval](data/models/comparison/20261206T182532Z/station_week.png)

### Why MEPS can be 8 °C off in the north

On cold days, the dashboard shows very large MEPS errors at many northern stations. For example, Kvikkjokk-Årrenjarka on
22 December 2026 at 09:00, when the station measured **−21.6 °C**:

| Forecast made | 24 h before | 12 h before | 6 h before | 1 h before |
|---|---|---|---|---|
| MEPS | −11.9 °C | −12.1 °C | −12.6 °C | −13.7 °C |
| Corrected | −16.0 °C | −20.9 °C | −21.2 °C | −21.2 °C |

This is not a bug: the values match MET Norway's files. But it does not mean that MEPS was 8 °C wrong for the whole
area either. MEPS forecasts an average for a 2.5 km square, and we compare it with one thermometer. On calm, clear winter
nights, the coldest air collects at the bottom of valleys, as around this station, so the station can be much colder than
the rest of its square. MEPS was probably also too warm for the area, as no square within about 20 km was below −16 °C. We
cannot tell how much each part contributes. Our model does better because it sees the station's latest readings.

Such large differences are rare. MEPS was 8 °C off or more in 0.7 % of the test year's hours in the north (above 64°N) and
0.03 % in the south (below 60°N). In the north, this rises to about 5 % when it is colder than −15 °C.

**Retraining over time.** A live model keeps getting new data, so we simulated retraining it once a year. The
model was first trained on one year, then updated seven times, each time continuing from the previous version and
training on the next year only. Every version was scored on the same test year. More data helps temperature (MAE
3.5–6 % lower after 8 years than after 1), while precipitation stays flat. However, a model retrained from scratch on all
8 years at once (stars) is another 5–6 % better than the last update.

![Test-year MAE after each yearly update](data/models/comparison/20261206T182532Z/yearly_updates.png)

**Live operation.** Because retraining from scratch did better, the live model is retrained from scratch on the 1st
of every month. It trains on everything up to a year before and sets the intervals on that last year. The live model is the Transformer that won the comparison above, retrained
from scratch each month. The first retrain, in December 2026, trained on 11.3 million samples in 22 minutes on one
GPU, and was about as accurate as the version scored in the comparison.

The hourly forecasts are shown on a [web dashboard](https://daniel-ruijs--forecast-correction-web-web.us-east.modal.run). A map shows the corrected temperature at every station. For a
chosen station, it shows the next 24 h with MEPS, the corrected forecast and the 90 % interval, how far off both were
over the last 7 days, and recent forecasts next to what was observed.

![Dashboard: map of corrected temperatures and a station's forecast](docs/dashboard/overview.png)

**Extension: WeatherNext 2.** WeatherNext 2 is a pretrained global weather model from Google DeepMind. Run on past
weather data (ERA5), it sums up the large-scale weather near each station as 512 numbers, which we gave the
Transformer as an extra input. It was trained and scored on the same splits as the models above, against the same
Transformer without the extra input. With all 512 numbers the Transformer got worse (skill −0.005), as it memorised
the training years. Compressed to their 16 main patterns, they helped slightly (+0.0005 to +0.002), about
as much as two training runs differ by chance. Details in
[`src/forecast_correction/wn2/README.md`](src/forecast_correction/wn2/README.md).

**Limitations**

- **Raw MEPS is not a finished forecast.** We compare with MEPS at the grid cell, while our model also sees the
  station's own latest readings. MET Norway, for example, [corrects MEPS temperatures with observations](https://www.met.no/publikasjoner/met-info/_/attachment/inline/72b46136-5c85-4384-b49c-0b13397e90a5:367c7e5aca011457c817c1169a332bd8deb62117/met-info-20-2026.pdf)
  before publishing them on Yr, and we have not compared with such a forecast. The results show that we improve MEPS at
  these stations. They do not show that we have a better weather model, since ours needs MEPS as input.
- **Only at stations it was trained on.** Every model is tested on new times, but at the same 142 stations. We do not
  know how well it generalizes to other stations, and it needs recent observations from the station it corrects.
- **Drizzle on dry hours.** On dry hours the model predicts about 0.02 mm of rain on average where MEPS correctly
  says 0. That is why precipitation barely improves over all hours, and why many southern stations are worse than
  MEPS (by up to about 20 %). Setting very small amounts to 0 would likely fix most of it.
- **Same interval size everywhere.** Each output has one interval size, for example ±1.4 °C for temperature at
  +1 h, used at every station, in every season and in all weather.
  So precipitation intervals miss most rain, and for temperature the share of actual values inside varies from 78 %
  to 99 % between stations and from 83 % (February) to 94 % (October) between months. Sizes that depend on the
  station, season or weather would fix this without retraining the model.

## Running the code

The code needs Python 3.14 and [uv](https://docs.astral.sh/uv/). Full-data runs and the live system run on Modal.

```bash
uv sync                                    # install
uv run modal setup                         # log in to Modal (opens a browser)
uv run pytest                              # tests (add -m fit to also train small models)

# download the data once, locally, then upload it to Modal
uv run fc-data stations                    # SMHI station list (10 s)
uv run fc-data obs                         # SMHI hourly observations since 2016 (6 min)
uv run fc-data meps                        # MEPS forecasts at each station (~2 days)
uv run modal volume put forecast-correction-raw data/raw raw

# build the samples, then train on Modal
uv run modal run -m forecast_correction.modal_train::build_features --start 2016-11 --end 2026-11
uv run modal run --detach -m forecast_correction.modal_train::train_gpu --args "fit transformer --months 2016-11:2024-11"
# the other models, compare, refit, calibrate, test and report run the same way, see src/forecast_correction/models/README.md

# start the live system
uv run modal deploy -m forecast_correction.modal_app      # hourly data update and forecasts
uv run modal deploy -m forecast_correction.modal_train    # monthly retraining
uv run modal deploy -m forecast_correction.modal_web      # dashboard
```

Every step also runs locally on a subset (the full ten years need up to 150 GB of memory and a GPU), e.g.
`uv run fc-train fit xgboost --months 2025-03:2025-06 --stations 98230,188790`.
