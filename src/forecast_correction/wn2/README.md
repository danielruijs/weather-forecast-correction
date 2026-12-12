# WeatherNext 2 head (extension, #17)

Optional extension, separate from the selected core model (#12). Plan: a frozen pretrained WeatherNext 2
backbone gives a representation of the large-scale weather near each station; a small head trained by
us combines it with our tabular features to predict MEPS's error ([project plan](../../../docs/project-plan.md#weathernext-2-head-extension)).

This directory holds **step 1 of #17, the feasibility check** (the go / no-go point; result: go), and **step 2,
the latents for every 6-hourly snapshot**, and **step 3, the head** (`models/wn2_head.py`), trained and evaluated.

```
uv run modal run -m forecast_correction.modal_wn2::main    # feasibility run on one snapshot (2022-12-01 12Z), L4 GPU
uv run modal deploy -m forecast_correction.modal_wn2       # the extraction runs on the deployed app
uv run python -m forecast_correction.modal_wn2             # latents for every month (skips months already done)
```

| file | what |
|---|---|
| `grid.py` | numpy only: conservative 0.25° → 1° regrid, k-nearest mesh nodes with inverse-distance weights, area-weighted RMSE |
| `era5.py` | snapshots (t − 6 h, t, t + 6 h) from public Google Cloud stores in WN2's input layout |
| `model.py` | WN2-Mini, frozen, returning the mesh latents together with the +6 h forecast |
| `feasibility.py` | the measurement run, the full-run estimate and the go / no-go verdict |
| `extract.py` | latents for every snapshot, one file per month; `load()` reads them back |
| `runs.py` | the head study's runs: paths, labels and head/control pairs (report, dashboard and page read them) |
| `dashboard_entries.py`, `dashboard_refresh.py` | the dashboard's WN2 entries, and their daily rewrite (standard library only) |
| `requirements.txt` | the WN2 environment (Modal image and local tests) |
| `../modal_wn2.py` | the Modal app (own image: Python 3.12, JAX + CUDA, `weathernext` v0.3.0) |

## Tests

The model needs JAX and DeepMind's `weathernext`, which the project's Python 3.14 environment does not have, so
there are two suites:

```
uv run pytest                                              # includes tests/test_wn2_*.py (numpy only); skips tests/wn2/

# once: the WN2 environment (Python 3.12, CPU JAX)
uv venv -p 3.12 .venv-wn2
VIRTUAL_ENV=.venv-wn2 uv pip install -r src/forecast_correction/wn2/requirements.txt
VIRTUAL_ENV=.venv-wn2 uv pip install --no-deps "git+https://github.com/google-deepmind/weathernext.git@v0.3.0"

for f in tests/wn2/test_*.py; do PYTHONPATH=src .venv-wn2/bin/python -m pytest $f --confcutdir=tests/wn2; done
```

About 16 minutes on CPU; downloads ~300 MB once. Run the files one at a time: the whole folder in one process holds the
model, the fake stores and several snapshots at once and needs more than 8 GB of RAM.

`tests/wn2` runs everything offline against local zarr stores built from DeepMind's 1° sample input (`fakes.py`), with
the real Mini_<2023 weights on CPU:

- **layout:** a WeatherBench2-shaped store reproduces the sample exactly, and the model inputs, targets and forcings
  equal what DeepMind's demo extracts from its own file;
- **regrid:** a 0.25°/0.5° ARCO-shaped store (descending latitude, extra levels holding poison values, static fields
  with a time axis) gives exactly the plain-numpy regrid of the same data for every variable and level, sits on the
  sample much closer than a 1° shift or a north-south flip would, and keeps the SST land mask;
- **HRES:** variables come from the HRES store, SST from ERA5 six days earlier, static fields from ERA5; reads are cached;
- **model:** 10,242 mesh nodes in degrees; the captured latents equal the mesh transformer's output taken by an
  independent route (haiku method interception on the unpatched model), the capture leaves the forecast unchanged and
  is undone afterwards; latents deterministic per seed; the +6 h forecast beats persistence;
- **feasibility run:** end to end with three stations: report, latents file, comparisons, estimate and verdict.

## The backbone

Google DeepMind's open-source WeatherNext 2 ([github.com/google-deepmind/weathernext](https://github.com/google-deepmind/weathernext),
code Apache 2.0, other materials CC BY 4.0; weights in the public `dm_graphcast` bucket). The only 1° ("Mini")
checkpoints are **WeatherNextCyclones_Mini**: the same FGN architecture and outputs as WN2, trained separately.

| checkpoint | trained on data through | use here |
|---|---|---|
| `WeatherNextCyclones_Mini_<2023` (227 MB) | 2022 | **default**: lies inside our training period (→ 2023-11-22), so the backbone has seen nothing of validation, calibration or test |
| `WeatherNextCyclones_Mini_<2024` | 2023 | overlaps the first 5 weeks of validation (2023-11-23 → 12-31); `--split 2024` |
| 0.25° WN2 / Cyclones (4 × 735 MB) | 2022–2024 | need an H100 (README); not planned |

Architecture (config `WeatherNextCyclones_Mini.json`): 1° grid (181 × 360) → GNN encoder → icosahedral mesh
(5 refinements, 10,242 nodes, ~2° apart) → 16-layer mesh transformer (width 512, 4 heads) → GNN decoder → grid.
Inputs: two times 6 h apart (t − 6 h, t) of 6 variables on 13 pressure levels (T, Z, U, V, W, Q), 2 m temperature,
MSLP, 10 m wind, SST, plus static orography and land-sea mask and time-of-day/year forcings. No precipitation input.

**The representation we keep** is the mesh state after the transformer (the decoder's input): 512 numbers per node.
Per station: its 3 nearest nodes, inverse-distance weighted. FGN draws a 32-number noise vector per forward pass;
a fixed seed makes the latents a deterministic function of the input. On GPU the transformer must use
`triblockdiag_mha` attention (the default `splash_mha` is a TPU kernel), as in DeepMind's demo.

## Feasibility run: what it measures

One container, one snapshot (default 2022-12-01 12Z):

1. load the checkpoint (download volume and time, parameter count, mesh);
2. read the ERA5 snapshot from ARCO-ERA5 (0.25°) and regrid it to 1° (bytes and seconds per time);
3. forward pass twice: compile time, steady time per snapshot, peak GPU memory, deterministic and finite latents;
4. the +6 h forecast against ERA5 at t + 6 h and against persistence, for 2 m temperature, MSLP, Z500 and T850;
5. how far the station latents move (cosine similarity, ‖a − b‖ / ‖a‖) when the input changes:
   ERA5 6 h earlier (real weather change, the scale), WeatherBench2's 1° ERA5 (our regrid vs theirs), and the
   HRES analysis (the live input; see below);
6. what the full run would take: ERA5 terabytes, hours of reading and GPU, stored size.

Output: `report.json` and `latents.npz` (station and Sweden-region latents, node indices and weights) under
`/wn2/feasibility/<run_id>/` on the training Volume; `report.json` also in `data/wn2/feasibility/<run_id>/`.

## Go / no-go (set before the run)

| # | criterion | why |
|---|---|---|
| 1 | loads and runs on one 24 GB GPU (L4); latents finite and deterministic | the frozen backbone must be cheap to run ~15k times |
| 2 | +6 h forecast beats persistence on all four checks | otherwise the inputs are built wrong (units, orientation, levels) and the latents mean nothing |
| 3 | full run (2016-11 → 2026-11, ~14.6k 6-hourly snapshots) ≤ 1 day wall-clock with ≤ 20 containers, and ≤ ~$80 on Modal | the plan's budget for the extension (~$30–80 on top of the core models) |
| 4 | HRES-input latents closer to the ERA5 ones than ERA5 6 h earlier is (median relative difference) | if the live input moves the representation more than 6 h of weather does, a head trained on ERA5 is not usable live |

Criterion 4 failing does not stop an offline result (train and test on ERA5), but then the head cannot go live without
retraining on HRES. If our regrid and WeatherBench2's 1° ERA5 give practically the same latents, the full run can use
the small 1° copy until 2023-01-10 and ARCO only after, which roughly halves the reading.

## ERA5 (training, test) vs HRES (live)

ERA5 cannot be the live input: even ERA5T arrives about 5–6 days late (ARCO-ERA5 on 2026-12-10: final ERA5 to
2026-08-31, ERA5T to 2026-12-04). Live, the input would be ECMWF's operational HRES analysis from the free open data.

| | ERA5 (train / val / cal / test) | HRES open data (live) |
|---|---|---|
| source | ARCO-ERA5 0.25° on Google Cloud; WeatherBench2 1° copy until 2023-01-10 | ECMWF open data, IFS `oper` stream, step 0 of the 00/06/12/18 UTC runs (AWS, Azure, Google mirrors; `ecmwf-opendata` client) |
| available | ERA5T ~5–6 days after, final ~2–3 months after | step 0 at base + 7 h 34 min (00Z, 12Z) and base + 6 h 27 min (06Z, 18Z), measured below |
| kept | the whole archive | the last ~12 runs (2–3 days): must be fetched every 6 h, like MEPS |
| model behind it | reanalysis: one fixed IFS cycle, ~31 km, consistent over the years | operational analysis: the current IFS cycle, ~9 km, changes with upgrades |
| grid | 0.25°, regridded by us to 1° | 0.25° (0.1° as well from 2026-10-20); same regrid |
| levels | 37 → the 13 | the same 13 (+ 10 hPa) |
| variables | all inputs | T, Z, U, V, W, Q, 2 m T, MSLP, 10 m wind: yes. **SST: not in open data** → newest ERA5T SST (~6 days old; SST changes slowly) or skin temperature over sea. Orography and land-sea mask: static, from ERA5 |

Consequences for the head:

- **Point-in-time rule.** Like a MEPS run (usable at `run_time + 3 h`), a latent is usable from
  `base_time + L`, with L the HRES open-data delay. Measured on 2026-12-12 from the `Last-Modified` time of each
  run's step-0 file (`data.ecmwf.int/forecasts/<day>/<HH>z/ifs/0p25/oper/`, all 14 runs still online, 9–12 Dec):
  identical every day, step 0 appears at base + 7 h 34 min for 00Z and 12Z and base + 6 h 27 min for 06Z and 18Z.
  So live a latent is usable from the next whole hour, at most 8 h after its base time; the 9 h used here is set by
  ERA5 (below) and is conservative live. Training rows must use the newest
  latent with `base_time + L ≤ t`, even though ERA5 exists for every hour, so training never sees a fresher
  atmosphere than live would. The latent is then 9–15 h old at issue time. With ERA5 the delay must also be at least
  9 h for a second reason: its 12-hour assimilation windows let the 00Z and 12Z analyses use observations up to
  `s + 9 h`.
- **Input shift.** HRES analyses are sharper and biased differently from ERA5. DeepMind fine-tuned the
  operational WN2 on HRES for this reason; the Mini README does not say whether the Mini checkpoints were.
  The feasibility run measures the effect on one 2022 snapshot with WeatherBench2's HRES analysis (`hres_t0`,
  2016 → 2023-01-10, which, like open data, lacks SST: filled with ERA5 SST from 6 days earlier).
- If the head is ever used live, a stricter test is to evaluate it on test-year latents computed from HRES.
  Open data keeps only ~3 days, so that needs either archiving HRES from now on or another archive (e.g. TIGGE).

## Results (2026-12-10, run `20261210T082201Z`): **go**

One snapshot, 2022-12-01 12Z, Mini_<2023, 142 stations, NVIDIA L4 on Modal (jax 0.12.1, weathernext 0.3.0,
deterministic GPU ops). Report: `/wn2/feasibility/20261210T082201Z/report.json` on the training Volume.

| # | criterion | measured | pass |
|---|---|---|---|
| 1 | runs on a 24 GB GPU, latents finite and reproducible | peak 3.5 GB GPU; latents 10,242 × 512, finite, bit-identical across runs | ✓ |
| 2 | +6 h forecast beats persistence | 2 m T 0.89 vs 2.66 K; MSLP 42 vs 247 Pa; Z500 27 vs 234 m²/s²; T850 0.53 vs 1.44 K | ✓ |
| 3 | full run ≤ 1 day on ≤ 20 containers | ~1.5 h wall-clock on 20 containers (24 container-hours of reading, 6.1 L4-hours of forward passes) | ✓ |
| 4 | HRES input moves latents less than 6 h of weather | median relative change 0.13 (HRES) vs 0.27 (6 h); cosine ≥ 0.97 for every station | ✓ |

Costs and sizes:

- **Model:** 56.7 M parameters, 227 MB download, compile 15 s, then **1.5 s per snapshot** on the L4.
- **ERA5 from ARCO:** **681 MB per time** (more than the plan's 0.5 GB: all 37 levels come in one chunk), 5.4 s
  read + 0.4 s regrid. All 14,697 snapshots (2016-11 → 2026-11, 6-hourly): **10.0 TB**. Using WeatherBench2's 1° copy
  (70 MB per time) until 2023-01-10 and ARCO after: **4.5 TB**.
- **Stored:** 2.1 GB of station latents (float16), 0.6 GB for the 40 mesh nodes in the Sweden box.
- **Stations:** nearest mesh node 83 km away (median), at most 130 km.

What the comparisons show:

- **Our regrid = WeatherBench2's.** Fields agree to ~1e-6 of their spread and the station latents to 0.1 % (median,
  0.3 % max), so the two sources can be mixed: WB2 1° until 2023-01-10, ARCO after.
- **HRES vs ERA5 input.** Fields differ by 1.6 % (T) to 15 % (10 m wind) of their spread, vertical velocity by 71 %.
  The +6 h forecast is somewhat worse from HRES (2 m T 1.15 vs 0.89 K, T850 0.83 vs 0.53 K), which suggests Mini was
  trained on ERA5, but the station latents change half as much as 6 h of weather does. A head trained on ERA5
  latents should transfer to HRES live; how much skill it loses is for the test-year evaluation to show.

Found on the way (fixed, now covered by tests):

- **GPU non-determinism.** Without `--xla_gpu_deterministic_ops=true` the same input gave latents that were not
  bit-identical between runs (the GNN's scatter-adds sum in a different order each time).
- **SST mask.** WeatherBench2 keeps a 1° SST cell if any of its 0.25° sources is sea. Our first rule (at least half)
  masked 61 of 272 coastal and Baltic cells around Sweden and moved coastal station latents by up to 22 %; with WB2's
  rule the two inputs give the same latents.
- **ARCO's time axis is allocated to 2050**; unpublished times read as NaN, so the reader refuses all-NaN fields.

## Latents for every snapshot (step 2)

A **snapshot** `s` (00/06/12/18 UTC) is the model run on ERA5 at `s − 6 h` and `s`; its latents describe the
atmosphere at `s`. Every snapshot from 2016-10-31 00Z (a day before the first training month) to 2026-11-22 18Z is
extracted: 14,700 snapshots in 122 monthly files. Which snapshot an issue time may use is decided when the head's
training rows are built, with the point-in-time rule above (`s + L ≤ t`).

`/wn2/latents/mini2023_seed0/<YYYY-MM>.npz` on the training Volume (version = checkpoint + seed):

| array | shape | what |
|---|---|---|
| `times` | (n,) datetime64 | snapshot times `s`, 6-hourly, UTC |
| `source` | (n,) str | `wb2` (WeatherBench2 1°, until 2023-01-10 18Z) or `arco` (ARCO-ERA5 0.25° → 1°, after) |
| `station_id`, `node_index`, `node_weight`, `node_km` | (142,), (142, 3) | each station's 3 nearest mesh nodes and inverse-distance weights |
| `station_latents` | (n, 142, 512) float16 | the stations' weighted node latents |
| `region_node_index`, `region_node_lat/lon` | (40,) | every mesh node in 53–71° N, 8–27° E (all station nodes included) |
| `region_latents` | (n, 40, 512) float16 | their latents, for other station weightings without rerunning the model |

`<YYYY-MM>.json` holds the snapshot count, sources, timings and provenance (checkpoint, seed, attention, device,
XLA flags, git commit). `extract.load(dir)` concatenates months and checks they share stations and nodes and that
times strictly increase.

How it runs: one spawned call per month on the deployed app, at most 20 L4 containers. Each loads the model
once; per snapshot it reads only the new input frame (the +6 h target is a template, never read) while the GPU
runs the previous snapshot. Files are written atomically and finished months are skipped, so the job can simply be
run again after a failure. (`modal run` with `starmap` cancelled long months when the client's map ended; spawning on
the deployed app does not depend on the client.)

Pilot checks (2022-12, 2023-01):

- the extracted 2022-12-01 12Z latents are **bit-identical** to the feasibility run's WB2-input latents;
- at the WB2 → ARCO switch (2023-01-10 18Z → 01-11 00Z) the latents change by 0.78 (median relative change over
  stations), the most in the two months, but a feasibility run on 2023-01-10 12Z shows both sources giving the same
  latents to 0.1 % (0.46 % max) while that day's 6-h change was 0.54, and the next transition (ARCO on both sides)
  is 0.75: a stormy day, not the source switch;
- per snapshot on an L4: 1.6 s forward; reading adds ~0 s for WB2 months (overlapped) and ~3 s for ARCO months.

### Result (2026-12-10, commit `6a13aba`)

All 122 months, **14,700 snapshots**, 0 failures, in **13.3 L4 container-hours** (~1 h wall-clock, ≤ 20 containers;
1.5 s forward and 1.7 s waiting for reads per snapshot). 2.6 GB on the Volume.

Checked on the downloaded files:

- complete: exactly the expected 6-hourly times, 2016-10-31 00Z → 2026-11-22 18Z; all values finite (|x| ≤ 24.7);
  stations and nodes identical in every file; the same commit, checkpoint, seed, device (L4) and deterministic
  XLA flag in every `.json`;
- sources: `wb2` for 9,052 snapshots, exactly up to 2023-01-10 18Z, `arco` for the 5,648 after;
- reproducible: the two pilot months, extracted again with `--force`, are bit-identical to the first extraction;
- station latents equal the inverse-distance mix of the stored region latents (to float16 rounding, 0.015);
- no level shift at the source switch: the mean station-latent norm steps +1.04 from the 60 days before 10 January
  2023 to the 60 days after, within the same seasonal step in other years (+0.31 to +1.34); yearly means 22.5–23.1
  (2016: 24.5, only its winter months);
- one file came down corrupted once (bad CRC in `2024-07.npz`); the copy on the Volume is intact (two fresh downloads
  identical and valid). `np.load` raises on such a file, so it cannot pass silently.

## The head (step 3)

`models/wn2_head.py`, model `wn2_transformer`: the selected Transformer (#10, `transformer/v1`'s config) with a third
branch for the station's WN2 latent, joined before the final MLP. Everything else is the Transformer's: features,
loss, early stopping on validation (it could be refit like any model, `refit_config`, but no refit was run). Issue time `t` gets the newest snapshot with `s + 9 h ≤ t` (the live HRES
delay). 9 h is also the smallest delay that keeps ERA5's assimilation window before `t`: ERA5 analyses in 12-hour
4D-Var windows (09–21 and 21–09 UTC), so the 00Z and 12Z analyses use observations up to `s + 9 h`; the model refuses
`latent_delay_h < 9`. `use_latents=false` is exactly the Transformer: the control.
`latent_pcs=k` feeds the k leading whitened principal components of the training latents instead of all 512.

```
uv run modal run --detach -m forecast_correction.modal_train::train_gpu --args \
    "fit wn2_transformer --months 2016-11:2024-11 --run-id pca16_s0 --param seed=0 --param latent_pcs=16"
uv run modal run --detach -m forecast_correction.modal_train::train_gpu --args \
    "predict /data/models/wn2_transformer/pca16_s0 --split test --months 2025-10:2026-11"
uv run modal run -m forecast_correction.modal_wn2::wn2_report     # → /wn2/head/report.{md,json} on the Volume
uv run modal run -m forecast_correction.modal_wn2::wn2_dashboard  # → the dashboard cache ("wn2", "wn2:station:<id>")
```

**On the dashboard.** The station page has a section "WeatherNext 2 extension (offline evaluation)" after "How the
forecasts did": the validation/test scores of the Transformer and every WN2 run, the latents' effect per seed, and
test-year MAE per horizon (raw MEPS, the Transformer, the WN2 head with 16 PCs) for the selected station and for all
stations. It is an evaluation, not a live forecast: `wn2/dashboard_entries.py` builds the entries once from the
stored test predictions and `modal_wn2::wn2_dashboard` writes them to the dashboard Dict (the hourly predictor's
`Dict.update` leaves them alone). Dict entries expire after 7 days without reads or writes, so
`modal_wn2::refresh_dashboard` (daily, on the deployed WN2 app) rewrites them from the saved `dashboard.json`. Without the entries the page shows no section.

**Protocol.** Plan §6 splits: train → 2023-11-22, early stopping and every choice on the validation year; the test
year (2025-11-23 → 2026-11-22) is reported, never used to choose. Each variant is paired with a control of the same
code, data, splits and seed, so head − control is the latents' effect; two seeds give its noise. The first variant
(all 512 latents) overfit; exactly one follow-up was fixed before its result: 16 principal components. That choice
followed the training and validation curves, but the first report had already scored the 512-latent runs on the test
year (−0.0033), so the test year was not unseen when the follow-up was chosen. Nothing is calibrated or published
(`live.py` serves the newest `published_model.json`), and the core selection of #12 stays as it is.

The comparison is between candidate runs with the same training cutoff (2023-11-22): `transformer/v1` is the run
that won #12's selection. The published model is a different run, that Transformer refit on train + validation and
calibrated, so its test-year scores differ from `transformer/v1`'s.

Deviations from #17:

- The 1° checkpoint is `WeatherNextCyclones_Mini`: no other WN2 Mini at 1° exists (same architecture, trained
  separately).
- Both readings of "train a head" are evaluated: the whole Transformer retrained with the latent branch, and (as the
  issue words it) only a new head on the frozen #12 Transformer (`base_run`: its encoder and head-input layer copied
  and fixed). Each has its own paired controls.
- The HRES delay was measured over 14 runs (9–12 Dec 2026; at most 7 h 34 min); a longer sample, or ECMWF changing its
  dissemination schedule, would be worth rechecking before going live.
- The dashboard section and its daily refresh were added on request; #17 asks only for an extension result.

Runs (`/models/wn2_transformer/<id>`, L40S; retrained arms at commits `a62f7b8` / `f476334`, 16–30 min each; frozen-head
arm at `f467b04`, 11–12 min each, 119,296 parameters frozen):

| run | latents | seed | epochs (best) | best val loss |
|---|---|---|---|---|
| `ctrl_s0` | none (= Transformer) | 0 | 14 (8) | 0.5928, identical to `transformer/v1` epoch by epoch |
| `ctrl_s1` | none | 1 | 8 (2) | 0.5920 |
| `head_s0` | all 512 | 0 | 7 (1) | 0.6015 |
| `head_s1` | all 512 | 1 | 10 (4) | 0.6011 |
| `pca16_s0` | 16 PCs | 0 | 18 (12) | 0.5903 |
| `pca16_s1` | 16 PCs | 1 | 15 (9) | 0.5924 |
| `fhead_ctrl_s0` | none, head on the frozen `transformer/v1` | 0 | 11 (5) | 0.5938 |
| `fhead_ctrl_s1` | none, head on the frozen `transformer/v1` | 1 | 11 (5) | 0.5929 |
| `fhead_pca16_s0` | 16 PCs, head on the frozen `transformer/v1` | 0 | 7 (1) | 0.5915 |
| `fhead_pca16_s1` | 16 PCs, head on the frozen `transformer/v1` | 1 | 6 (0) | 0.5920 |

All latent runs had a latent for 100 % of training and validation rows.

### Results (`/wn2/head/report.md`)

Score = the selection rule's mean RMSE skill over the 8 outputs, on hours every model predicts.

| | validation: head − control (seed 0, seed 1) | seed spread | test year: head − control |
|---|---|---|---|
| all 512 latents | **−0.0058, −0.0050** | 0.0006 | −0.0025, −0.0042 |
| 16 principal components | **+0.0017, +0.0005** | 0.0015 | +0.0019, +0.0016 |
| 16 principal components, head on the frozen Transformer | **+0.0012, +0.0004** | 0.0005 | +0.0016, −0.0001 |

Validation ranking:

| rank | model | score |
|---|---|---|
| 1 | wn2_pca16_s0 | 0.2485 |
| 2 | wn2_fhead_pca16_s0 | 0.2476 |
| 3 | wn2_fhead_pca16_s1 | 0.2473 |
| 4 | wn2_pca16_s1 | 0.2471 |
| 5 | wn2_fhead_ctrl_s1 | 0.2469 |
| 6 | transformer | 0.2468 |
| 7 | wn2_ctrl_s0 | 0.2468 |
| 8 | wn2_ctrl_s1 | 0.2466 |
| 9 | wn2_fhead_ctrl_s0 | 0.2464 |
| 10 | lstm | 0.2458 |
| 11 | wn2_head_s1 | 0.2416 |
| 12 | wn2_head_s0 | 0.2410 |
| 13 | xgboost | 0.2166 |
| 14 | rolling_bias | 0.0088 |
| 15 | raw | 0.0000 |

Test year (reporting only):

| rank | model | score |
|---|---|---|
| 1 | wn2_fhead_pca16_s0 | 0.2473 |
| 2 | wn2_pca16_s0 | 0.2470 |
| 3 | wn2_pca16_s1 | 0.2464 |
| 4 | wn2_fhead_ctrl_s1 | 0.2463 |
| 5 | wn2_fhead_pca16_s1 | 0.2461 |
| 6 | wn2_fhead_ctrl_s0 | 0.2457 |
| 7 | transformer | 0.2451 |
| 8 | wn2_ctrl_s0 | 0.2451 |
| 9 | wn2_ctrl_s1 | 0.2447 |
| 10 | lstm | 0.2447 |
| 11 | wn2_head_s0 | 0.2426 |
| 12 | wn2_head_s1 | 0.2406 |
| 13 | xgboost | 0.2245 |
| 14 | rolling_bias | 0.0109 |
| 15 | raw | 0.0000 |

What this says:

- **All 512 latents hurt** (−0.005, 10–20× the seed spread). Training loss falls well below the control's while
  validation rises: a 512-number vector that is nearly unique per station and snapshot lets the head memorise the
  training years' weather. Precipitation +1 h improves (MAE 0.069 vs 0.073–0.077 on validation), temperature does not.
- **16 principal components help a little**: positive for both seeds on validation and on the test year; temperature
  MAE at +6/+12 h about 0.5–1 % lower. On validation the gain (+0.0011) is of the size of the seed spread, so the
  evidence is modest; the test year agrees in sign (+0.0017, spread 0.0006) but is not used to decide.
- **A head on the frozen Transformer gains about as much** (+0.0012, +0.0004 on validation, above its seed spread of
  0.0005), training only 44k parameters in 11 minutes. So the latents add a little information the Transformer's own
  features lack; most of the forecast skill is already there.
- Under the selection rule the PCA head would rank first (0.2485 vs the Transformer's 0.2468); as #17 asks, it stays
  an extension and the core model is unchanged. Going live would need HRES latents within the hourly pipeline
  (open data has no SST; latents 9–15 h old at issue time) and the scores above re-measured on HRES latents.
