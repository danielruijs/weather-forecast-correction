# Features

Point-in-time features and labels shared by every model (#6–#10) and the live predictor (#13).
One **sample** = one station at one **issue time** `t` (a whole UTC hour). All times are UTC.

```
uv run fc-features build --start 2016-11 --end 2026-11   # data/features/YYYY-MM{,_seq}.parquet, ~1 s and ~1.3 GB RAM per month
uv run fc-features example                                     # examples/features/ (committed, 2 stations × 1 day)
```

```python
from pathlib import Path

from forecast_correction.features.builder import LABELS, Features, build_live, tabular_feature_columns

f = Features.load(Path("data/features/2025-05"))     # or examples/features/example
X = f.table.select(tabular_feature_columns(f.table))  # tabular models
y = f.table.select(LABELS)                            # 8 labels, fixed order
f.seq, f.mask                                         # sequence models: (n, 24, 18) float32, NaN = missing

live = build_live()                                   # #13: same features for the current hour, no labels
```

Row `i` of `f.table` and `f.seq[i]` are the same sample. Rows are sorted by `issue_time`, then `station_id`.

## What is available at issue time `t`

| input | rule | example, `t` = 14:00 |
|---|---|---|
| MEPS run | newest run **on disk** with `available_time` (= `run_time` + 3 h) ≤ `t`; a missing run falls back to the previous one | 06Z run (12Z is available at 15:00) |
| observations | up to `t − 1 h` (`OBS_DELAY_H`): SMHI publishes an hour 15–40 min after it. The plan's §5 said "up to `t`"; the data handover in #18 corrected it | 13:00 and earlier |
| station position | the `station_positions` period containing `t` | |
| grid cell | `grids/{grid}` of the selected run (the grid changed in 2017-09 and 2020-02) | |

Live mode applies the same rules to whatever is on disk, so replay and live give identical features
(`test_replay_equals_live`), provided the hourly update for `t` has finished: call `build_live` after it
(#13), or the `t − 1 h` observations and a just-published run may not be on disk yet. A sample needs a run less than
48 h old; older ones have no lead left for `t + 1 h`, so the row is left out. If no run from the last 72 h is on
disk, `build_live` raises `FileNotFoundError`; the predictor should keep its previous snapshot.

Replay assumes every record arrived on time: a run at `run_time + 3 h`, an observation within the hour. The raw
files are backfilled afterwards, so a run published late or an observation that arrived late is in the replayed
training row but was missing live. #13 archives the features it actually issued, which records this. Training
observations are mostly quality-checked (`archive`), live ones unchecked (`latest`).

All datetimes are UTC-aware; naive ones raise. The 14:00 example gives leads 9, 14, 20 and 32 at the four horizons.

## Labels

`err_{var}_{h}h = observed − forecast` at `target_time_{h}h = t + h`, where the forecast is the **selected run's**
value at that hour (the `fc_{var}_{h}h` column). So `corrected = fc_{var}_{h}h + predicted err`.

`LABELS` order (every model outputs its 8 predictions in this order):

```
err_t2m_1h, err_t2m_6h, err_t2m_12h, err_t2m_24h, err_precip_1h, err_precip_6h, err_precip_12h, err_precip_24h
```

A label is null when the observation or the forecast is missing. Filter per label, not per row: e.g. Stockholm
has precipitation only from 2024. For the §6 split, `issue_time` decides which split a row belongs to, and a label whose
`target_time_{h}h` lies after the training cutoff must not be trained on: `mask_labels_after(table, cutoff)` nulls exactly
those labels (the last 24 h of issue times before the cutoff keep their shorter-horizon labels).

## Tabular columns (`f.table`, 236 columns with labels)

| group | columns |
|---|---|
| keys (not features) | `station_id`, `issue_time`, `run_time`, `grid`, `target_time_{h}h` |
| run | `run_age_h` (t − run_time; 3–8 normally, more after missing runs), `lead_{h}h` |
| current error | `cur_err_t2m`, `cur_err_precip`: obs − selected run's forecast at `t − 1 h` |
| observation history | `obs_{var}_lag{k}`, k = 1 … 24 = the hour `t − k h`; var ∈ `t2m, precip, rh, mslp, wind_u, wind_v` |
| MEPS at target | `fc_{var}_{h}h`, var ∈ `t2m, precip, precip_3x3, rh, mslp, wind_u, wind_v, cloud, sw`; `fc_{t2m,precip}_{h}h_m1` / `_p1` at target −1 h / +1 h |
| station | `lat`, `lon`, `elevation` (station), `cell_elevation` (MEPS terrain), `elev_diff` = cell − station |
| time | `hour_sin/cos`, `doy_sin/cos` of `t`; `target_hour_{h}h_sin/cos` |
| labels | the 8 `LABELS` (absent in live mode) |

`h` ∈ {1, 6, 12, 24}. `tabular_feature_columns()` gives the model inputs (everything except keys and labels).
It leaves out `station_id`; add it as a categorical feature if your model should use it.

## Sequence (`f.seq`, `f.mask`)

Shape `(n, 24, 18)`. The time axis runs **oldest → newest**: index 0 = `t − 24 h`, index 23 = `t − 1 h`.
Channels (`SEQ_CHANNELS`, in order):

```
obs_t2m, obs_precip, obs_rh, obs_mslp, obs_wind_u, obs_wind_v,                          # SMHI at that hour
meps_t2m, meps_precip, meps_precip_3x3, meps_rh, meps_mslp, meps_wind_u, meps_wind_v,   # MEPS at that hour
meps_cloud, meps_sw,
meps_lead, hour_sin, hour_cos
```

MEPS for a past hour comes from the newest run that was available at `t` **and** has lead ≥ 1 at that hour
(lead 0 has no precipitation or radiation). For hours after the selected run started, that is the selected
run itself. Earlier hours come from older runs. `meps_lead` says which lead was used.

Combine the sequence with the station and target-hour columns from `f.table` (the "head" inputs in plan §7).
`{stem}_seq.parquet` also holds `station_id` and `issue_time`, so the two files can be checked against each other
after filtering; `Features.load` keeps them aligned.

## Missing inputs

Nothing is filled. In the table a missing value is **null**; in `seq` it is **NaN**, and `mask` is `False` there.
Causes: no observation that hour (SMHI writes no row), a variable the station lacks (`mslp` at 46 stations, wind at
Stockholm), a lead beyond the stored 48 h after several missing runs, or a station that stopped reporting (Kvarn,
Jokkmokk, Boden in 2026-11). Normalise, then replace NaN (e.g. with 0) and feed `mask` (or the obs part of it)
as extra channels. Wind is given as u/v (east/north, m/s) for both sources; SMHI direction 0 = calm → (0, 0).

## Worked example

`examples/features/example.csv`, Stockholm-Observatoriekullen (98230), `t` = 2025-05-14 14:00. Checked by
hand against the raw files (`test_real_hand_worked_example`):

```
run_time 2025-05-14 06:00, run_age_h 8
                     lead   fc_t2m   obs_t2m   err_t2m   fc_precip  obs_precip  err_precip
+1 h  2025-05-14 15:00   9    10.12      9.7     −0.42      0.08        0.0       −0.08
+6 h  2025-05-14 20:00  14     6.70      5.4     −1.30      0.05        0.0       −0.05
+12 h 2025-05-15 02:00  20     6.75      6.4     −0.35      0.13        0.3       +0.17
+24 h 2025-05-15 14:00  32    14.02     13.8     −0.22      0.0         0.0        0.0
obs_t2m_lag1 = 11.6 (13:00), cur_err_t2m = −0.55, elev_diff = 21.9 − 43.1 = −21.2 m, obs_wind_* = null (no sensor)
```

Every station gets a row, also stations that have stopped reporting; the predictor (#13) picks the eligible ones.

## Size

All 142 stations, one month ≈ 100k rows: ~40 MB table + ~7 MB sequence, so ~6 GB for 2016–2026. Build on Modal,
or build only the months and stations you need locally (`build_range(start, end, station_ids)`). Rebuild the newest
month as data arrives: its last hours have rows without history or labels yet.
