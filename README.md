# MDM3-Mindear-Project

Sound field reconstruction for the MindEar SoundTracker app: simulated venue sound maps are sampled by virtual "phones", and four interpolation models are compared on how well they rebuild the full map from those readings.

## Repository structure

```
MDM3-Mindear-Project/
├── sound_maps/
│   ├── basic/          early, simple sound fields (point sources, moving source, background noise)
│   └── venues/         final venue simulations (concert, stadium, F1) and phone sampling
├── models/
│   ├── idw/            Inverse Distance Weighting
│   ├── kriging/        Ordinary Kriging (no buffer / buffer / intensity-aware buffer)
│   ├── gaussian_process/   Gaussian Process regression (RBF kernel)
│   ├── diffusion_lms/  Diffusion LMS (distributed estimation across phones)
│   └── ensemble/       Stacked ensemble: weighted blend of the tuned GP, IDW (dB) and diffusion LMS
├── calibration/        phone calibration experiment (wind tunnel) data and processing
└── analysis/           shared comparison of all models on the same data, results and figures
```

Every script and notebook finds the repo root by itself, so they can be run from the repo root or opened from their own folder.

## Setup

Python 3.10 or later with numpy, scipy, matplotlib and pandas:

```bash
pip install -r requirements.txt
```

## Sound maps

### `sound_maps/venues/` (current pipeline)

| File | Purpose |
|---|---|
| `final_concert_map.py` | Concert venue: directional speakers, wall reflections, acoustic treatment. |
| `final_stadium_map.py` | Football stadium: time-varying crowd noise, chanting, goal celebrations, reflections. |
| `final_race_track_map.py` | F1 race track, driven by `final_synchronised_f1.csv`. |
| `final_single_wall.py` | Shared wall geometry and acoustic material properties. |
| `final_extract_sound_venues.py` | Places phones and extracts their readings (perfect phones). |
| `bias_and_variance_extract_sound_venues.py` | Same as above but adds phone measurement error, chosen with `phone_error` (see [Phone settings](#phone-settings)). Also holds the grid layout used in the analysis, which keeps grids symmetric in non-rectangular audience areas. |
| `final_visualise_microphone_configurations.py` | Plots the phone layouts over a sound map. |
| `visualise_microphone_configurations_for_report.py` | Report version of the phone layout figure (all 15 configurations for one venue). Choose the venue at the top of the file. |
| `visualise_sound_maps_for_report.py` | Report figure of the three simulated ground-truth maps side by side (`ground_truth_combined.png`). |
| `final_test_input_for_interpolate_venue.py` | Minimal example of preparing the inputs for an interpolation model. |

Each venue's `load_sound_map()` returns `sound_maps`, `x`, `y` and `allowed_mask` (where phones can be placed).

`prepare_interpolation_data(...)` takes these plus phone counts (**10, 30, 50, 100, 250**) and layouts (**random, grid, clustered**) and returns, for each `(count, layout)`:

- `phone_positions` — (N, 2) phone coordinates
- `phone_levels` — (T, N) readings in dB, one row per time step
- `query_positions` — (M, 2) audience locations to predict
- `true_levels` — (T, M) simulated truth, for evaluation only
- `evaluation_mask` — query points that are not phone locations (score models on these)

### `sound_maps/basic/` (early development)

`point_source.py`, `multiple_point_sources.py`, `single_moving_point_source.py`, `distributed_background_noise.py`, with `extract_sound.py` for sampling them.

## Models

All four models take the same inputs, `phone_positions (N,2)`, `phone_levels (T,N)`, `query_positions (M,2)`, and return predicted levels `(T, M)` in dB.

| Folder | Model code | Testing / results |
|---|---|---|
| `models/idw/` | `idw_model.py` — `idw(...)` and `choose_p_k(...)` (leave-one-out tuning of power `p` and neighbours `k`) | `run_idw.py` (basic maps), `run_idw_venue.py` (concert + stadium), `test_idw.py` (pytest) |
| `models/kriging/` | `Ordinary_Kriging_Model_no_buffer.py`, `_buffer.py`, `_buffer_diffusion.py` (intensity-aware safety cushion) | `Ordinary_Kriging_Model_Test_Runs.ipynb`, `all_predicted_sound_maps.png` |
| `models/gaussian_process/` | `gp_all_model.py` (RBF GP, fixed 15 m length scale), `gp_tuned.py` (same GP with length scale and noise level tuned by leave-one-out on the phones), `gp_kernel_and_predict.py` | `gp_all_sampling.py` → `gp_all_model.py` → `gp_all_test.py` (run in that order), `gp_all_model.ipynb`, `gp_sampling.py`, `gp_tast.py`, `gp_working_final_*.ipynb` |
| `models/ensemble/` | `stacked_ensemble.py` — `StackedEnsemble`: blends the tuned GP, IDW (dB) and diffusion LMS. The blend weights are chosen by 5-fold cross-validation on the phones only, and a base model whose map has impossible values is dropped | `analysis/compare_models.py --models ensemble` |
| `models/diffusion_lms/` | `diffusion_lms_model.py` — `DiffusionAcousticLMS` | `diffusion_fianl_testing.ipynb`, `Diffusion_lms_model_testing.ipynb`, `diffusion_final_testing_results.csv` |

`idw(...)` and the kriging class in `Ordinary_Kriging_Model_buffer_diffusion.py` take a `domain` option: `"energy"` (default) averages readings as linear energy (10^(L/10)); `"db"` averages the dB values directly.

### Running

From the repo root, for example:

```bash
python3 models/idw/run_idw_venue.py
python3 -m pytest models/idw/test_idw.py
python3 models/gaussian_process/gp_all_sampling.py
python3 models/gaussian_process/gp_all_model.py
python3 models/gaussian_process/gp_all_test.py
```

Notebooks can be opened from anywhere inside the repo. Scripts save their figures and outputs next to themselves.

## Model comparison (`analysis/`)

| File | Purpose |
|---|---|
| `compare_models.py` | Runs the models on exactly the same phones, readings and time steps (10–250 phones; random, grid, clustered; 5 seeds) and scores them at audience points without a phone. One CSV per phone setting in `analysis/results/`. Already-finished rows are skipped, so a new model can be added and run on its own. |
| `plot_comparison.py` | RMSE and under-prediction against phone count, perfect vs uncalibrated phones, and the summary tables. |
| `plot_heatmaps.py` | RMSE and 95th-percentile under-prediction for all 15 phone configurations at each venue. |
| `plot_pareto.py` | Pareto-optimal phone configurations (accuracy, hearing-safety risk and number of phones) and the selected configuration per venue. |
| `plot_example_maps.py` | Reconstructed maps and error maps for each model, including each venue at its selected configuration. |
| `diffusion_convergence.py` | Checks whether diffusion LMS needs more iterations at high phone counts. |

Each script lists its options at the top of the file. The figures and tables can be redrawn from the saved CSVs without re-running any models, for example:

```bash
python3 analysis/plot_comparison.py --readings real_calibrated --models idw_db kriging_db gp_tuned diffusion --tag part2_db_comparison
python3 analysis/plot_heatmaps.py
python3 analysis/plot_pareto.py --readings real_calibrated                       # all layouts
python3 analysis/plot_pareto.py --readings real_calibrated --tag realistic \
    --allow concert=random,clustered f1=random,clustered                         # no grids at standing venues
python3 analysis/plot_example_maps.py --selected all_layouts --readings real_calibrated
python3 analysis/diffusion_convergence.py --plot-only
```

To re-run the models themselves (slow):

```bash
python3 analysis/compare_models.py --readings perfect
python3 analysis/compare_models.py --readings real_phones
python3 analysis/compare_models.py --readings real_calibrated
```

Models compared by default: IDW and kriging (each averaging in energy and in dB), the GP with its length scale and noise level tuned by leave-one-out on the phones, diffusion LMS, and the stacked ensemble of the tuned GP, IDW (dB) and diffusion. Stadium uses every 5th time step and F1 every 20th to keep run time down. To add a model, write a `run_<name>(phone_positions, phone_levels, query_positions)` function returning `(T, M)` predictions in dB, add it to `MODELS` in `compare_models.py` and give it a line style in `STYLE` in `plot_comparison.py`.

### Phone settings

Set by `PHONE_ERROR` in `sound_maps/venues/bias_and_variance_extract_sound_venues.py` and chosen with `--readings`:

| Setting | In the report | Meaning |
|---|---|---|
| `perfect` | perfect phones | true levels at the phones, no error (appendix results) |
| `real_phones` | uncalibrated phones | each phone has a fixed offset taken from one of the six phones in the calibration experiment, plus 3.2 dB random noise on every reading |
| `real_calibrated` | calibrated phones | the same phones and noise, with each phone's offset removed, as the app would after calibration (main results) |
| `pooled` | not used | the calibration's pooled error model: −12.81 dB on every reading plus 10.93 dB noise |
| `legacy` | not used | the earliest setting, −2.59 dB with 1.89 dB noise |

### Results (`analysis/results/`)

- `model_comparison_<setting>.csv`: the raw results that every figure and table is built from.
- `figures/` and `tables/`, one folder per part of the analysis:
  - `part1_model_maps`: example maps from every model (early comparison, including the energy-averaging versions).
  - `part2_db_comparison`: the four dB models against phone count, and the diffusion LMS convergence check.
  - `part3_ensemble`: the same with the stacked ensemble added, and its weights.
  - `heatmaps`, `pareto`: the configuration comparison and selection.
  - `reconstructed_maps`, `example_maps_optimal`: maps at the selected configurations.

## Calibration

`calibration/` holds the phone calibration experiment: `SoundTracker_Calibration_Kit/` (raw recordings, processed data, analysis summaries, reference meter log, protocol notes) and `Data_Processing_Script.ipynb`, which processes it (run from inside `calibration/`). Older zipped snapshots of the kit are in `calibration/archives/`.

## Known issues

- `gp_working_final_f1.ipynb`, `gp_working_final_maps_concert.ipynb` and `gp_working_final_stadium.ipynb` import `gp_working_final_*.py` scripts that are not in the repo, so they only show saved outputs and cannot be re-run yet.
- One stadium cell near the end of `Ordinary_Kriging_Model_Test_Runs.ipynb` imports `Ordinary_Kriging_Model`, which no longer exists; it needs pointing at one of the three kriging files.
