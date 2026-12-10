# WeatherNext 2 head (extension, #17)

Optional extension, separate from the selected core model (#12). Plan: a frozen pretrained WeatherNext 2
backbone gives a representation of the large-scale weather near each station; a small head trained by
us combines it with our tabular features to predict MEPS's error ([project plan](../../../docs/project-plan.md#weathernext-2-head-extension)).

This directory holds **step 1 of #17: the feasibility check**, the go / no-go point before scaling.

```
uv run modal run -m forecast_correction.modal_wn2          # feasibility run on one snapshot (2022-12-01 12Z), L4 GPU
```

| file | what |
|---|---|
| `grid.py` | numpy only: conservative 0.25° → 1° regrid, k-nearest mesh nodes with inverse-distance weights, area-weighted RMSE |
| `era5.py` | snapshots (t − 6 h, t, t + 6 h) from public Google Cloud stores in WN2's input layout |
| `model.py` | WN2-Mini, frozen, returning the mesh latents together with the +6 h forecast |
| `feasibility.py` | the measurement run, the full-run estimate and the go / no-go verdict |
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

PYTHONPATH=src .venv-wn2/bin/python -m pytest tests/wn2 --confcutdir=tests/wn2   # minutes on CPU; downloads ~300 MB once
```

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
| available | ERA5T ~5–6 days after, final ~2–3 months after | after ECMWF's real-time dissemination, roughly 7–9 h after the run's base time (to measure) |
| kept | the whole archive | the last ~12 runs (2–3 days): must be fetched every 6 h, like MEPS |
| model behind it | reanalysis: one fixed IFS cycle, ~31 km, consistent over the years | operational analysis: the current IFS cycle, ~9 km, changes with upgrades |
| grid | 0.25°, regridded by us to 1° | 0.25° (0.1° as well from 2026-10-20); same regrid |
| levels | 37 → the 13 | the same 13 (+ 10 hPa) |
| variables | all inputs | T, Z, U, V, W, Q, 2 m T, MSLP, 10 m wind: yes. **SST: not in open data** → newest ERA5T SST (~6 days old; SST changes slowly) or skin temperature over sea. Orography and land-sea mask: static, from ERA5 |

Consequences for the head:

- **Point-in-time rule.** Like a MEPS run (usable at `run_time + 3 h`), a latent is usable from
  `base_time + L`, with L the HRES open-data delay (assume 9 h until measured). Training rows must use the newest
  latent with `base_time + L ≤ t`, even though ERA5 exists for every hour, so training never sees a fresher
  atmosphere than live would. The latent is then 9–15 h old at issue time.
- **Input shift.** HRES analyses are sharper and biased differently from ERA5. DeepMind fine-tuned the
  operational WN2 on HRES for this reason; the Mini README does not say whether the Mini checkpoints were.
  The feasibility run measures the effect on one 2022 snapshot with WeatherBench2's HRES analysis (`hres_t0`,
  2016 → 2023-01-10, which, like open data, lacks SST: filled with ERA5 SST from 6 days earlier).
- If the head is ever used live, a stricter test is to evaluate it on test-year latents computed from HRES.
  Open data keeps only ~3 days, so that needs either archiving HRES from now on or another archive (e.g. TIGGE).

## Results

Pending the first run.
