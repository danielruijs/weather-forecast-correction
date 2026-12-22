# Models

One shared training flow (#23) that every model plugs into: the baselines (#6), XGBoost (#7),
TabPFN-3.5-Fast (#8), LSTM (#9) and Transformer (#10). Inputs are the feature files from
[`features/`](../features/README.md); outputs are the 8 errors in `LABELS` order.

```
uv sync
uv run fc-train models                                             # models and their config fields
uv run fc-train fit raw --example                                  # smoke run on the committed example
uv run fc-train fit xgboost --months 2025-03:2025-06 --stations 98230,188790
uv run fc-train fit lstm --months 2025-03:2025-06 --param max_epochs=10
uv run fc-train predict data/models/xgboost/<run_id> --split test --months 2025-03:2025-06
uv run fc-train tabpfn-download                                    # once: accept the license, weights → data/pretrained/tabpfn/
uv run fc-train tabpfn-bench --months 2025-03:2025-06 --station 98230 --label err_t2m_1h
uv run pytest                    # fast tests;  uv run pytest -m fit  trains every model on small synthetic data
```

`--param field=value` sets any config field (JSON values, e.g. `--param 'grid=[{"max_depth": 6}]'`).

## Flow

| step | where | what |
|---|---|---|
| data loading | `data.py` | `load_features(month_stems(...), station_ids)`; `subset`/`concat` keep `table` and `seq` aligned |
| splits | `data.py` | `PLAN_SPLITS` = plan §6 (train → 2023-11-22, then 365-day val, cal, test); `Splits.chronological` = pilot blocks (default 60/20/10/10 % of the loaded range). `select(f, splits, name)` cuts by `issue_time` and nulls labels whose target lies past the split (`mask_labels_after`) |
| model interface | `base.py` | `fit(train, val) -> info`, `predict(f) -> (n, 8)`, `save`/`load`; `make_model(name, **config)`, `load_model(dir)` |
| output format | `predictions.py` | `to_predictions(f, pred, model)`: long rows, one per sample × variable × horizon (below) |
| evaluation | `predictions.py` | `metrics(rows)`: per model × variable × horizon; `fit_intervals`/`add_intervals`: 90 % intervals; `rank_models`: the selection rule (below) |
| runs | `runner.py` | `fit_run`: fit → save → **reload** → predict val; `predict_run`: any split of a saved run |

`--splits auto` uses the plan's dates when the data cover them, otherwise pilot blocks. A run is
written to `data/models/{model}/{run_id}/`:

```
model/                       saved model (model.json + model files)
run.json                     config, splits, row counts, fit facts (chosen params, best epoch, ...), runtime and memory, machine, git commit, metrics
predictions_{split}.parquet  prediction rows
metrics_{split}.parquet      metrics
```

**Timing** is recorded for every run, so models can be compared on cost as well as accuracy:

| where in `run.json` | what |
|---|---|
| `fit.seconds`, `fit.ms_per_train_sample` | wall time of `fit` (tuning and early stopping included) |
| `val.predict` / `evaluations.{split}.predict` | `seconds` and `ms_per_sample` for the whole split, and `live_hour_seconds` for one live hour (all stations at the split's last issue time, what the hourly predictor does) |
| `*.peak_rss_mb`, `*.gpu_peak_mb` | peak process memory (since process start) and, for torch on CUDA, peak GPU memory |

Before predicting a split, the runner gives the model the 31 days of rows just before it
(`set_history`), so the rolling bias starts each split with a full 30-day window. Load the month
before the split too (e.g. `--months` one month earlier), or the first days fall back to 0.

## Prediction rows

| column | |
|---|---|
| `model`, `station_id`, `issue_time` | |
| `variable`, `horizon_h` | `t2m` / `precip`, 1 / 6 / 12 / 24 |
| `target_time` | `issue_time + horizon_h` |
| `forecast` | raw MEPS at the target hour |
| `pred_err` | predicted observed − forecast; null when the model has no prediction (e.g. TabPFN for a station without context) |
| `corrected` | `forecast + pred_err`, precipitation clipped at 0 mm |
| `err`, `observed` | actual error and observation (null if unknown or live) |

Metrics compare `pred_err` with `err`: `mae`, `rmse`, the same for raw MEPS (`mae_raw`, `rmse_raw`),
`skill = 1 − mae / mae_raw`, `skill_rmse = 1 − rmse / rmse_raw`; for precipitation also `mae_wet`/`rmse_wet` and their raw versions (observed or forecast
> 0.1 mm) and `hit_rate` (rain/no-rain at 0.1 mm, corrected vs observed; `hit_rate_raw` for MEPS).

## Model selection and intervals

**Selection rule** (fixed before any test result is looked at): rank the candidates with
`rank_models` on their **validation** prediction rows only. Hours where any candidate has no
prediction are dropped for all of them, so every model is scored on the same hours. Score = mean
RMSE skill (1 − RMSE / raw MEPS RMSE) over the 8 outputs, each output weighted equally, so °C
and mm/h count equally and no horizon dominates. RMSE, not MAE: most hours are dry, so MAE
rewards a model that predicts no rain, while RMSE punishes missed showers. It also matches the
squared-error training loss. MAE stays the headline metric in the result figures; the rain/no-rain
hit rate is reported but does not decide. Highest score wins. Raw MEPS (score 0) is always in the
ranking, so the winner must beat the uncorrected forecast; if `raw` comes first, no model does, and
a tie with `raw` goes to `raw`. Pass `models=` (the expected candidates) so a candidate with no
validation rows raises instead of dropping out; an output that loses every common hour (one model
lacks it) also raises, rather than leaving the score averaged over fewer outputs. The test year is
never used to choose.

**Metric definitions:** wet hour = observed or raw MEPS precipitation > 0.1 mm. These are the same
hours for every model, and `n_wet` is the denominator. `hit_rate` = share of all scored hours where
rain (> 0.1 mm) in the corrected forecast agrees with the observation: (hits + correct dry hours) / n.
A group with no wet hours gets null wet metrics.

**Intervals** (split conformal): `fit_intervals(cal_rows)` gives `q` per model × output as the
⌈(n + 1) · 0.9⌉-th smallest |err − pred_err| on the calibration year. If n is too small for that
rank, or the model or output has no calibration rows, `q` is inf. `add_intervals(rows, q)` sets
`lower`/`upper` = forecast + pred_err ± q, with precipitation's bounds clipped at 0.
`metrics` then also reports `coverage` (over all scored hours; an hour without bounds counts as not
covered), `n_interval` (hours with bounds) and mean `width`.

### Comparison flow (#12)

```
# 1. every candidate on the plan splits (train → 2023-11-22, validation year); one run per model
uv run fc-train fit raw --months 2016-11:2024-11
uv run fc-train fit xgboost --months 2016-11:2024-11          # ... rolling_bias, last_error, tabpfn, lstm, transformer
# 2. rank on validation and freeze the winner → data/models/comparison/<id>/model_selection.json
uv run fc-train compare data/models/raw/<run_id> data/models/xgboost/<run_id> ...
# 3. refit the winner on train + validation (→ new run with an empty validation split)
uv run fc-train refit data/models/comparison/<id>/model_selection.json --months 2016-11:2024-11
# 4. calibrate: predict the calibration year, fit the intervals, write published_model.json next to model_selection.json
uv run fc-train calibrate data/models/<winner>/<refit_id> --months 2024-10:2025-11
# 5. score the test year: the refit winner (with intervals) and every candidate run
uv run fc-train predict data/models/<winner>/<refit_id> --split test --months 2025-10:2026-11
# 6. report: test table with training cutoffs + the three figures, next to model_selection.json
uv run fc-train report data/models/comparison/<id>/model_selection.json data/models/<winner>/<refit_id>
# 7. yearly updates (#16): one warm-started checkpoint per added year, each scored on the test year
uv run fc-train yearly data/models/comparison/<id>/model_selection.json --months 2016-11:2026-11
```

**Yearly updates** (plan §6, step 7; run on Modal, where the selection's run paths are): checkpoints end on every 23 November from 2017 to the final
training cutoff (2024-11-23), so 8 checkpoints. The first trains from scratch on the winner's first
training hour → 2017-11-22; each later one starts from the previous checkpoint's weights and
normalisation (`init_from`) and trains on its new year only, with the refit's epochs and learning
rates. The normalisation stays the first checkpoint's, `head_flagged` included: a head column without
gaps in that year gets no present flag later, and its later gaps are filled with that year's mean.
`init_from` refuses a checkpoint with another network size. All checkpoints are fit and listed in `yearly_checkpoints.json` (cutoff, dates and sample count
of the new year, run, warm start) before any predicts the test year; each is then scored on that same
year (`predictions_test.parquet` in its run, `data/models/<winner>/yearly-<stamp>-<cutoff>/`). The test
metrics of every checkpoint go to `yearly_mae.parquet` and the curve to `yearly_updates.png`, next to
`model_selection.json`. Running it again trains nothing: it scores the checkpoints already in
`yearly_checkpoints.json` (resumes a run that failed after freezing them). The published model is drawn as a star when `report` has written its test metrics. Only the sequence models' update is implemented (XGBoost's continued boosting
and TabPFN's growing context are not). On Modal: `train_gpu --args "yearly ... --months 2016-11:2026-11"`.

**Monthly retraining** (#15): `fc-train retrain --cutoff 2026-12` updates the active model for the month
starting at the cutoff, using only labels known then. It retrains the comparison's published model from scratch
with the same config (the refit's epochs), on everything from its first training hour up to cutoff − 365 days.
Warm-started updates lost 5–6 % on temperature to such a retrain in #16. It then calibrates the intervals on the
365 days before the cutoff, so they cover every season. The record (with a `retrain` entry:
cutoff, train and calibration windows, the record its config came from) is written as `candidate.json`, loaded the way the hourly
predictor loads it, and only then renamed to `comparison/<id>/monthly/YYYY-MM/published_model.json`. The
hourly predictor uses the newest month of the newest comparison, else the comparison's own record. A failed run
publishes nothing, so the previous model stays active. A month that is already published is not retrained again,
so there is one version per month. On Modal, `modal_train.retrain` runs it on the 1st of each month at 06:00 UTC
after rebuilding the previous month's features (`modal deploy -m forecast_correction.modal_train`).

Full-data runs go to Modal (`forecast_correction/modal_train.py`): the same commands, run in a
container, with features and runs on the `forecast-correction-training` Volume:

```
uv run modal run -m forecast_correction.modal_train::build_features --start 2016-11 --end 2026-11
uv run modal run --detach -m forecast_correction.modal_train::train --args "fit rolling_bias --months 2016-11:2024-11"
uv run modal run --detach -m forecast_correction.modal_train::train_gpu --args "fit xgboost --months 2016-11:2024-11"
uv run modal run --detach -m forecast_correction.modal_train::train_gpu --args "fit lstm --months 2016-11:2024-11"
```

MEPS starts on 2016-11-08, so training starts there, not in January 2016. XGBoost, LSTM and Transformer
run on `train_gpu`, and so do the refit, calibrate and predict of such a winner; `train` has no GPU and
would fall back to CPU (for XGBoost's full search, likely past Modal's 24 h limit).

`model_selection.json` holds the splits, candidate runs, full validation ranking and the winner; it is
written before any test prediction exists; every candidate must have validation rows. The refit
reuses the winner's config plus what it chose on validation (`refit_config`: XGBoost's params and
tree count per output; the sequence models' best epoch and the learning rate of each of those
epochs, replayed because the plateau schedule has no validation to react to; TabPFN and the
baselines just use the longer history). It trains from the winner's own first training hour to the
end of validation, however early the loaded months start. After `calibrate`, every prediction of
that run gets `lower`/`upper` and its metrics `coverage`/`width`, including predictions made before
it; running `calibrate` again replaces the intervals everywhere. `calibrate` and `predict` refuse
`--stations` other than the run was fit on (order does not matter). `published_model.json`
lives only next to `model_selection.json` and is the record of what gets published: the volume and
path of the weights (`load_model(weights)`), model, version (run id), git commit, training cutoff,
stations, the 8 outputs and the input columns in order, and the interval half-widths. The git
commit ends in `-dirty` when the code (`src/`, `pyproject.toml`, `uv.lock`) had uncommitted changes,
since Modal uploads the working tree.

## Models

| model | inputs | notes |
|---|---|---|
| `raw` | — | predicts 0 |
| `last_error` | `cur_err_t2m` | MEPS's temperature error at the newest observed hour, repeated at every horizon; precipitation, and temperature without that observation, stay raw MEPS |
| `rolling_bias` | labels only | mean error of the same station, variable, horizon and UTC hour over the preceding 30 days, using only outcomes published by `t` (outcome of `u` at `+h` is usable when `u + h + 1 h ≤ t`, so +24 h uses days 2–30). Fallback: mean over all hours of those 30 days whose outcome is known, else 0. `explain()` says which was used. Rolls on through every split using the labels in the predicted rows; for live use pass the last 31 days with `with_history(table)` |
| `xgboost` | `tabular_feature_columns` | one regressor per output; every `grid` entry is fitted with early stopping on validation and the best per output is kept (`fit_info.chosen` in `run.json`). `device="auto"` uses CUDA when available, else CPU |
| `tabpfn` | `tabular_feature_columns` | one context per station × output = that station's training rows with a known label, newest `max_context` rows; saved as `contexts.parquet` + `contexts.json` (references). Needs the gated TabPFN-3.5 weights (accept the license once; TabPFN opens a browser or reads `TABPFN_TOKEN`) |
| `lstm`, `transformer` | `seq` + head columns | same inputs, loss and loop; only the encoder differs. Sequence normalised + 15 present-flags (33 channels); head = table features not in the sequence (MEPS at targets, run, current error, station, time) + present-flags. Masked MSE on standardised targets, early stopping on validation, best epoch kept in `model.pt` with normalisation stats and column order |

### TabPFN benchmark

`fc-train tabpfn-bench` fits the station's context and predicts its validation rows twice: the first
call includes building the model, the second is the steady-state cost per context. It writes
`data/models/tabpfn/bench-*.json` with context/query rows, times, peak GPU memory and
`estimate_full_run_h` = 142 stations × 8 outputs × (fit + predict). Compare with the plan's ~20 s
per fit at ~70k context / ~17k query rows; a pilot context is smaller, so scale accordingly.

Memory grows with context rows × feature columns (220) and with `n_estimators`: on CPU, 2.6k
context rows took ~4.3 GB with `n_estimators=1` and each extra estimator added ~1.7 GB, so a
16 GB laptop needs `--param n_estimators=1` and a few thousand context rows. `query_batch`
(default 2048) bounds the rows predicted per forward pass. Run the benchmark on the Modal GPU
before the full run.
