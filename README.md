# LIFT

## Overview

This repository provides the implementation of LIFT for sparse-sensor gas concentration field reconstruction. Original datasets, pretrained weights, and historical experiment outputs are not distributed. A synthetic demo is provided for functional verification. Users can adapt the data loaders to their own datasets.

## Installation

Run commands from the repository root with Python 3.10 or later. For the CPU demo:

```bash
python -m pip install -r requirements-cpu.txt
```

For full LIFT, install a CUDA build of PyTorch on Linux, a compatible CUDA toolkit and a C++ compiler for the Mamba selective-scan and filtered activation extensions. Install the experiment dependencies:

```bash
python -m pip install -r requirements.txt
```

Supply the external implementations needed by the selected model under their respective licenses:

| Model | External files relative to this directory |
| --- | --- |
| LIFT and CNO | CNO filtered activations in `training/filtered_networks.py` exporting `LReLu`, `LReLu_regular`, `LReLu_torch`, with `torch_utils/` and `dnnlib/` |
| LMO | `third_party/LMO_v2/models/lmo.py` and its dependencies |
| RecFNO | `RecFNO/model/fno.py` or `third_party/RecFNO/model/fno.py` |
| DM-PIGCN | `third_party/GasLeakagePIGCN_repo/` supporting `history_steps_k=0` and `training.target_time_indices`; pass its prior with `--ddpm-checkpoint` |

## Quick Start

```bash
python -m examples.synthetic_demo --device cpu
```

The demo creates temporary HDF5 records, constructs sparse observations and checks predictions, losses, gradients and reconstruction metrics. CPU mode exercises the wind-aware graph and a small ResNet separately. With the full dependencies, run the LIFT backbone with randomly initialized weights:

```bash
python -m examples.synthetic_demo --device cuda
```

## Model Architecture

LIFT encodes a sequence of observation masks, sparse readings and wind components. A wind-aware GCN exchanges features between sensors, and LNO fuses sensor features with the latent grid. A two-dimensional Mamba scan and a ConvGRU model spatial and temporal dependencies. The decoder predicts concentration and source logits.

Training combines reconstruction and source losses with an advection-diffusion residual and a frozen diffusion prior. The residual uses backward time differences, centered spatial differences and replicated boundaries. Set grid spacing, time step and diffusivity in consistent units. Prior pretraining uses training fields, with checkpoint selection on validation data. See [training](train.py) and the [simulation configuration](configs/lift_1pct.args).

## Input Format

Use one HDF5 file per sampling ratio. Each `Sample_*` group (numeric suffix) contains a sequence on a square grid:

| Dataset | Shape | Values |
| --- | --- | --- |
| `full_concentration` | T x H x H | Concentration targets |
| `sparse_coords` | N x 2 | Zero-based integer (x, y) grid indices |
| `sparse_values` | T x N x 1 | Readings in the same order as the coordinates |
| `wind_u`, `wind_v` | T each | Wind components |
| `source_mask` | H x H | Static source mask |

Provide finite values. Use the same concentration scale for readings and targets, fitted on training data only. The diffusion prior expects concentrations in [0, 1]. The loader constructs windows of length `--seq-len` with step `--stride` within each assigned group.

Use the same `LIFT_SPLIT_POLICY` for pretraining, training and evaluation. [Partitioning](datasets/splits.py) precedes window extraction. Checkpoints store the partition policy, bounds and membership fingerprint.

- `temporal` (default): supply integer group attributes `frame_start` and inclusive `frame_end` on a common timeline. Split at 80% and 90% of the frame span. Exclude records crossing a boundary.
- `conditions`: supply `split` (train, val or test), `les_run_id`, `inlet_wind_direction_deg` and `friction_velocity_m_s`. Each LES run and each direction/friction-velocity pair must belong to a single split.

See [synthetic records](examples/synthetic_demo.py) for a minimal writer and [preparation](datasets/preparation/) for sparse windows, layouts and grid transformations.

## Training

Replace the data path and use a fresh output directory:

```bash
python -m experiments.simulation.run_lift @configs/lift_1pct.args --data-root data/my_fields.h5 --outdir runs/demo
```

The driver fits a shared prior on the first ratio by default. To use an existing prior, specify `--diffusion-checkpoint PATH`. To resume one ratio, also supply `--resume runs/demo/1pct/checkpoints/latest_lift.pth` with the original settings. The example writes `config.json`, `metrics/` and `checkpoints/` under `runs/demo/1pct/`. Request validation plots with `--num-viz-samples N`.

For multiple ratios, replace `--data-root` with `--ratios 1pct 2pct --data-dir data --data-template 'fields_{label}.h5'`. Template fields are `{label}` (literal label), `{ratio}` (decimal points replaced by p) and `{grid_size}`. Use matching record identities across ratios.

### Measured sensor responses

Provide a JSON layout with your sensor IDs, normalized coordinates, column names and wind calibration. The [example](configs/sensor_layout_example.json) illustrates the schema; create a separate file for your own instruments. Put one CSV or XLSX file per release in a dedicated directory. Choose the number of background rows and observation counts for your data.

```bash
python -m tools.preprocess_sensors --data-root data/raw --layout configs/my_layout.json --baseline-rows 10 --outdir data/prepared
python -m experiments.real_sensors.run_real_sensor_field_pipeline @configs/real_sensors.args --input data/prepared/sensor_readings.csv --layout configs/my_layout.json --outroot runs/real_sensors/demo
```

Whole releases are assigned to splits. The largest absolute background-corrected response in the training releases sets one scale for all sensors and splits. Evaluation measures responses at held-out sensors. Prediction exports, figures and measurement audit files are opt-in.

## Evaluation

```bash
python -m evaluation.eval_learned_sparse_mean_std --preset lift --data-root data/my_fields.h5 --checkpoint runs/demo/1pct/checkpoints/best_lift.pth --outdir runs/demo/1pct/metrics/test
```

The evaluator checks the checkpoint partition and reports per-window metrics and aggregate means and sample standard deviations. For multiple models use `python -m evaluation.evaluate_manifest` with `--data-root`, `--outdir` and `--manifest` pointing to a CSV with columns `ratio,model,checkpoint` and optional `preset,embed_dim,depth`. Relative checkpoint paths resolve from the CSV directory. [Paired analysis](evaluation/analyze_paired_performance.py) matches windows and uses independent LES runs as the units for inference.

## Repository Structure

- `MambaNOModule_gas.py`, `CNOModule.py`, `models/`: backbones, sensor fusion, prior and registry.
- `datasets/`, `tools/`: loaders, preparation and input validation.
- `train.py`, `training/`: shared training, losses and model selection.
- `experiments/`: simulation, baselines, ablations, generalization and sensor response experiments.
- `evaluation/`, `visualization/`: metrics, paired statistics, timing and plots.
- `examples/`, `tests/`: functional examples and protocol tests. Run `python -m pytest -q tests` with the test dependencies installed.

## Citation

Cite [LIFT](https://github.com/strk1liker-pk/mno_suite) with the commit hash. Record the input version, partition policy and model configuration for each experiment.
