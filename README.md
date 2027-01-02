# LIFT

## Overview

LIFT reconstructs time-varying gas concentration fields from sparse sensor readings and wind measurements.

## Installation

Use Python 3.10 or later and run commands from the repository root. Install the CPU demo dependencies:

```bash
python -m pip install -r requirements-cpu.txt
```

To run LIFT on Linux, install PyTorch with CUDA support, a matching CUDA toolkit and a C++ compiler. Then install the experiment dependencies:

```bash
python -m pip install -r requirements.txt
```

Add the external components for your model under their respective licenses:

| Model | External files relative to this directory |
| --- | --- |
| LIFT and CNO | CNO filtered activations in `training/filtered_networks.py` exporting `LReLu`, `LReLu_regular`, `LReLu_torch`, with `torch_utils/` and `dnnlib/` |
| LMO | `third_party/LMO_v2/models/lmo.py` and its dependencies |
| RecFNO | `RecFNO/model/fno.py` or `third_party/RecFNO/model/fno.py` |
| DM-PIGCN | `third_party/GasLeakagePIGCN_repo/` supporting `history_steps_k=0` and `training.target_time_indices`; pass its prior with `--ddpm-checkpoint` |

## Quick Start

The CPU demo runs the wind-aware graph and a small ResNet on synthetic HDF5 sequences. It checks predictions, losses, gradients and reconstruction metrics.

```bash
python -m examples.synthetic_demo --device cpu
```

Run the full LIFT backbone on the GPU with synthetic inputs and randomly initialized weights:

```bash
python -m examples.synthetic_demo --device cuda
```

## Model Architecture

At each time step, the encoder maps the observation mask, sensor readings and wind components to a coarse grid. A wind-aware graph convolutional network (GCN) propagates features between sensors. At the bottleneck, LNO combines nearby sensor features at each grid location using distance-based weights.

A two-dimensional Mamba scan captures spatial dependencies. A ConvGRU carries the hidden state across frames. The decoder reconstructs the concentration field and predicts source logits for each frame.

The [training objective](train.py) combines concentration and source losses with an advection-diffusion residual and a diffusion prior. The residual uses backward time differences, centered spatial differences and replicated boundary values. A mask excludes source cells. Set the grid spacing, time step and diffusivity in [the configuration](configs/lift_1pct.args) using consistent units.

## Input Format

Use one HDF5 file per sampling ratio. Each `Sample_*` group (numeric suffix) contains a sequence on a square grid:

| Dataset | Shape | Values |
| --- | --- | --- |
| `full_concentration` | T x H x H | Concentration targets |
| `sparse_coords` | N x 2 | Zero-based integer (x, y) grid indices |
| `sparse_values` | T x N x 1 | Readings in the same order as the coordinates |
| `wind_u`, `wind_v` | T each | Wind components |
| `source_mask` | H x H | Static source mask |

Use finite values and fit a single concentration scale on the training set. Apply it to both sensor readings and targets across all splits. The diffusion prior expects concentrations in [0, 1].

The [loader](datasets/splits.py) partitions records before extracting windows of length `--seq-len` at intervals of `--stride` frames. Set `LIFT_SPLIT_POLICY` consistently for pretraining, training and evaluation:

- `temporal` (default): set integer attributes `frame_start` and `frame_end` (inclusive) on a shared timeline. The loader splits the timeline at 80% and 90% of its span and retains records that fall wholly within one interval.
- `conditions`: supply `split` (train, val or test), `les_run_id`, `inlet_wind_direction_deg` and `friction_velocity_m_s`. Each LES run and each direction/friction-velocity pair must belong to a single split.

See the [HDF5 example](examples/synthetic_demo.py) and [data preparation tools](datasets/preparation/) for creating sparse observations, varying sensor layouts and resampling grids.

## Training

Train LIFT on an HDF5 file and write the run to a new directory:

```bash
python -m experiments.simulation.run_lift @configs/lift_1pct.args --data-root data/my_fields.h5 --outdir runs/demo
```

The driver trains a shared denoiser on concentration fields from the training split of the first sampling ratio. It selects the checkpoint on the validation split and freezes the denoiser during LIFT training.

- Use `--diffusion-checkpoint PATH` to supply a trained prior.
- To resume a single ratio, pass the same prior and `--resume runs/demo/1pct/checkpoints/latest_lift.pth` with the original settings.
- The example writes `config.json`, `metrics/` and `checkpoints/` under `runs/demo/1pct/`. Use `--num-viz-samples N` to plot validation windows.

For multiple ratios, replace `--data-root` with `--ratios 1pct 2pct --data-dir data --data-template 'fields_{label}.h5'`. Template fields are `{label}` (literal label), `{ratio}` (decimal points replaced by p) and `{grid_size}`. Use matching record identities across ratios.

### Measured sensor responses

Copy the [layout template](configs/sensor_layout_example.json) to `configs/sensor_layout_local.json`. Enter the sensor IDs, normalized coordinates, column names and wind calibration, then remove the `example_only` key from the copy.

The default training, validation and test split requires at least three independent releases. Store each release in `data/raw/` as a CSV or XLSX file with a unique base name.

**Preprocess the readings.** This example estimates each sensor's background from the first 10 rows of each file. Each release needs at least 8 more readings for one input window.

```bash
python -m tools.preprocess_sensors \
  --data-root data/raw \
  --layout configs/sensor_layout_local.json \
  --baseline-rows 10 --outdir data/prepared
```

**Train and evaluate.** For three sensors, `--observed-counts 2,1` runs two experiments: observe two sensors and predict the third, then observe one sensor and predict the other two.

```bash
python -m experiments.real_sensors.run_real_sensor_field_pipeline @configs/real_sensors.args \
  --input data/prepared/sensor_readings.csv \
  --layout configs/sensor_layout_local.json \
  --observed-counts 2,1 --outroot runs/real_sensors/demo
```

The pipeline splits the data by release and normalizes all background-corrected readings by the largest absolute response in the training releases. It evaluates predictions at the held-out sensors.

## Evaluation

Evaluate the validation-selected checkpoint on the test split:

```bash
python -m evaluation.eval_learned_sparse_mean_std --preset lift --data-root data/my_fields.h5 --checkpoint runs/demo/1pct/checkpoints/best_lift.pth --outdir runs/demo/1pct/metrics/test
```

The evaluator checks the data partition against the checkpoint and reports RMSE, MAE, gradient RMSE and SSIM for each window. The summary gives the mean and sample standard deviation across windows.

For model comparisons, run `python -m evaluation.evaluate_manifest` with `--data-root`, `--outdir` and `--manifest`. The CSV manifest requires `ratio,model,checkpoint` and accepts `preset,embed_dim,depth`. Checkpoint paths are relative to the manifest directory. [Paired analysis](evaluation/analyze_paired_performance.py) matches windows and aggregates differences by LES run.

## Repository Structure

- `MambaNOModule_gas.py`, `CNOModule.py`, `models/`: backbones, sensor fusion, prior and registry.
- `datasets/`, `tools/`: loaders, preparation and input validation.
- `train.py`, `training/`: shared training, losses and model selection.
- `experiments/`: simulation, baselines, ablations, generalization and sensor response experiments.
- `evaluation/`, `visualization/`: metrics, paired statistics, timing and plots.
- `examples/`, `tests/`: synthetic inputs and protocol tests. Run `python -m pytest -q tests`.

## Citation

Cite [LIFT](https://github.com/strk1liker-pk/mno_suite) with the commit hash. Record the input version, partition policy and model configuration for each experiment.
