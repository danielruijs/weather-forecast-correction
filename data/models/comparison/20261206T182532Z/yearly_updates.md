# Yearly updates of the selected model (#16)

How much does each extra year of training data help the deployed model? Plan §6 simulates regular
retraining: the selected model (the Transformer) is updated once a year, and every update is scored on
the same test year (2025-11-23 → 2026-11-22, all 142 stations). Figure: `yearly_updates.png`.

![Test-year MAE after each yearly update](yearly_updates.png)

## How the checkpoints were made

- One checkpoint per year, ending on 23 November, so the last one has the published model's training
  cutoff (2024-11-22 23:00).
- Checkpoint 1 is trained from scratch. Each later checkpoint starts from the previous one's weights and
  is trained on **its new year only**, the update the plan sets for the sequence models.
- Every update trains as long as the published model: 9 epochs at learning rate 1e-3.
- The checkpoints were fixed in `yearly_checkpoints.json` before any of them predicted the test year.
- The calibration year (2024-11-23 → 2025-11-22) is not used, so the last checkpoint ends where the
  published model does.

| checkpoint | trained on (new year) | rows | warm start from |
|---|---|---|---|
| 1 (2017) | 2016-11-08 → 2017-11-22 | 1,294,614 | random weights |
| 2 (2018) | 2017-11-23 → 2018-11-22 | 1,243,920 | checkpoint 1 |
| 3 (2019) | 2018-11-23 → 2019-11-22 | 1,239,234 | checkpoint 2 |
| 4 (2020) | 2019-11-23 → 2020-11-22 | 1,247,328 | checkpoint 3 |
| 5 (2021) | 2020-11-23 → 2021-11-22 | 1,243,920 | checkpoint 4 |
| 6 (2022) | 2021-11-23 → 2022-11-22 | 1,243,920 | checkpoint 5 |
| 7 (2023) | 2022-11-23 → 2023-11-22 | 1,243,920 | checkpoint 6 |
| 8 (2024) | 2023-11-23 → 2024-11-22 | 1,247,328 | checkpoint 7 |

## Results

**Temperature MAE (°C)**

| years of data (cutoff) | +1 h | +6 h | +12 h | +24 h |
|---|---|---|---|---|
| 1 (2017-11-23) | 0.691 | 1.032 | 1.177 | 1.294 |
| 2 (2018-11-23) | 0.681 | 1.027 | 1.181 | 1.309 |
| 3 (2019-11-23) | 0.673 | 1.006 | 1.144 | 1.276 |
| 4 (2020-11-23) | 0.683 | 1.007 | 1.145 | 1.272 |
| 5 (2021-11-23) | 0.677 | 0.997 | 1.132 | 1.261 |
| 6 (2022-11-23) | 0.670 | 0.996 | 1.139 | 1.329 |
| 7 (2023-11-23) | 0.667 | 0.982 | 1.106 | 1.247 |
| 8 (2024-11-23) | 0.667 | 0.977 | 1.104 | 1.235 |
| published model, 8 years retrained from scratch | 0.634 | 0.918 | 1.036 | 1.159 |
| raw MEPS | 1.173 | 1.253 | 1.321 | 1.434 |

**Precipitation MAE, all hours (mm/h)**

| years of data (cutoff) | +1 h | +6 h | +12 h | +24 h |
|---|---|---|---|---|
| 1 (2017-11-23) | 0.0713 | 0.0745 | 0.0796 | 0.0899 |
| 2 (2018-11-23) | 0.0746 | 0.0792 | 0.0820 | 0.0972 |
| 3 (2019-11-23) | 0.0720 | 0.0736 | 0.0805 | 0.0869 |
| 4 (2020-11-23) | 0.0682 | 0.0734 | 0.0759 | 0.0867 |
| 5 (2021-11-23) | 0.0699 | 0.0757 | 0.0801 | 0.0897 |
| 6 (2022-11-23) | 0.0721 | 0.0704 | 0.0787 | 0.0848 |
| 7 (2023-11-23) | 0.0704 | 0.0713 | 0.0743 | 0.0835 |
| 8 (2024-11-23) | 0.0679 | 0.0721 | 0.0733 | 0.0846 |
| published model, 8 years retrained from scratch | 0.0688 | 0.0744 | 0.0738 | 0.0777 |
| raw MEPS | 0.0700 | 0.0732 | 0.0765 | 0.0823 |

**Precipitation MAE, wet hours (mm/h)**

| years of data (cutoff) | +1 h | +6 h | +12 h | +24 h |
|---|---|---|---|---|
| 1 (2017-11-23) | 0.391 | 0.402 | 0.427 | 0.439 |
| 2 (2018-11-23) | 0.395 | 0.419 | 0.433 | 0.452 |
| 3 (2019-11-23) | 0.390 | 0.397 | 0.408 | 0.426 |
| 4 (2020-11-23) | 0.383 | 0.400 | 0.415 | 0.429 |
| 5 (2021-11-23) | 0.396 | 0.409 | 0.423 | 0.445 |
| 6 (2022-11-23) | 0.397 | 0.398 | 0.428 | 0.428 |
| 7 (2023-11-23) | 0.391 | 0.396 | 0.410 | 0.428 |
| 8 (2024-11-23) | 0.399 | 0.399 | 0.406 | 0.427 |
| published model, 8 years retrained from scratch | 0.375 | 0.405 | 0.404 | 0.412 |
| raw MEPS | 0.491 | 0.508 | 0.526 | 0.561 |

## What it shows

- **Temperature improves with more years.** From 1 to 8 years, MAE drops 3.5 % (+1 h) to 6.2 % (+12 h).
  The gain is small but steady, with one bump at 6 years at +24 h. Every checkpoint beats raw MEPS by
  a wide margin.
- **Precipitation does not improve with more years.** On wet hours every checkpoint beats raw MEPS
  (about 0.40 against 0.49–0.56 mm/h), but the curve is flat. Over all hours it is noisy and often
  worse than raw MEPS, at +24 h for every checkpoint: most hours are dry, and MAE rewards predicting
  no rain. The published model shows the same pattern, which is why model selection uses RMSE.
- **Updating year by year is worse than retraining from scratch.** The last checkpoint and the
  published model have the same cutoff, but the published model, trained on all 8 years at once, is
  5–6 % better on temperature and 0.5–6 % better on wet-hour precipitation (except +6 h, where it is
  1.5 % worse). The same holds a year
  earlier: the comparison's Transformer, trained from scratch up to 2023-11-22, scores 0.632 / 0.921 /
  1.039 / 1.168 °C against checkpoint 7's 0.667 / 0.982 / 1.106 / 1.247 °C. Training on the new year
  only makes the model partly forget the older years.

**For live retraining (#15):** retrain on all the data, or mix older years into each update, rather
than fine-tuning on the newest data only.

## Files

- `yearly_checkpoints.json`: each checkpoint's cutoff, the dates and row count of its new year, its run
  directory on the `forecast-correction-training` Volume, and what it was warm started from.
- `yearly_mae.parquet`: every test metric of every checkpoint, per variable × horizon.
- Test predictions of each checkpoint: `predictions_test.parquet` in its run directory,
  `/data/models/transformer/yearly-20261212T123243Z-<cutoff>/` on the Volume.
