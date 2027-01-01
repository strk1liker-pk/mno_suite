# LIFT | Sparse-sensor gas concentration reconstruction

LIFT reconstructs time-varying, two-dimensional gas concentration fields from sparse sensor readings and wind observations. A wind-conditioned graph combines sensor readings, a spatial state-space block propagates features across the grid, and a ConvGRU models changes across frames. In the full simulation model, an advection–diffusion residual and a pretrained diffusion prior guide training.

The simulation experiments compare reconstructed fields with the full simulated fields. The gas release experiments compare reconstructed responses with measurements at held-out sensors.

This repository contains source code and example configurations. The original datasets, trained weights and experiment outputs are not distributed here.

## Synthetic demo

From the repository root, use Python 3.10 or later:

```bash
python -m pip install -r requirements-cpu.txt
python -m examples.synthetic_demo --device cpu
```

The demo creates ten temporary eight-frame HDF5 windows. It checks the LIFT wind-aware graph and a small ResNet separately on CPU, including gradients, the advection-diffusion loss and reconstruction metrics. It writes no checkpoints.

## Experiment guide

| Task | Entry point |
| --- | --- |
| Train LIFT at one or more sensor sampling ratios | [Simulation training driver](experiments/simulation/run_mambano_sparse_ratios_smooth.py) |
| Compare learned and interpolation baselines | [Baseline experiments](experiments/baselines/) · [Evaluation driver](evaluation/run_paper_mean_std_all.py) |
| Test model components and loss weights | [Component ablations](experiments/ablations/run_ablation_combo_1pct.py) · [Weight sensitivity](experiments/ablations/run_lift_sensitivity_experiments.py) |
| Change the grid resolution or sensor layout | [Resolution experiments](experiments/generalization/run_lift_generalization.py) · [Matched layout trials](experiments/generalization/run_lift_layout_consistent.py) |
| Reconstruct held-out sensor responses in real releases | [Field-readout pipeline](experiments/real_sensors/run_real_sensor_field_pipeline.py) |
| Measure model size and inference time | [Complexity benchmark](evaluation/benchmark_model_complexity.py) |
| Visualize ground truth and predictions | [Concentration-field evolution](visualization/viz_ground_truth_evolution_1pct.py) · [Model comparisons](visualization/viz_final_comparison_1pct.py) |

## Full installation

For LIFT, use Linux, Python 3.10 and a CUDA build of PyTorch compatible with the Mamba selective-scan extension. Install PyTorch before building the extension.

```bash
# From the repository root:
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -m pip install -r requirements.txt
```

**External model components.** Place compatible copies of the following components at the listed paths before training or evaluation. Each component retains its own license.

| Dependency | Expected location |
| --- | --- |
| Filtered activations and CUDA operators | `training/filtered_networks.py` exporting `LReLu`, `LReLu_regular`, `LReLu_torch`, plus `torch_utils/` and `dnnlib/` |
| LMO implementation | `third_party/LMO_v2/models/` |
| RecFNO implementation | `RecFNO/model/fno.py` or `third_party/RecFNO/model/fno.py` |
| DM-PIGCN current-frame baseline | `third_party/GasLeakagePIGCN_repo/` with support for `history_steps_k=0` and `training.target_time_indices` |

After installing the filtered activations and CUDA operators, run the full LIFT backbone on a synthetic 128 x 128 window with 164 sensors. This checks both output heads and backpropagation with randomly initialized weights. No diffusion checkpoint is needed for this check.

```bash
python -m examples.synthetic_demo --device cuda
python -m pytest -q tests
```

The RecFNO adapter test requires the external RecFNO implementation. The CPU demo has its own minimal dependencies.

## Data and checkpoints

The simulation workflow reads HDF5 files. The gas release workflow reads a CSV of processed sensor responses. For the 1% simulation example, place `avbp_structured_dataset_128_sparse_1pct.h5` in `data/`. Each `Sample_*` group contains one time window.

| HDF5 key | Shape in the 1% experiment | Contents |
| --- | --- | --- |
| `full_concentration` | `(8, 128, 128)` | Eight complete target fields |
| `sparse_values` | `(8, 164, 1)` | Concentration readings at 164 sensors |
| `sparse_coords` | `(164, 2)` | Grid indices in (x, y) order |
| `wind_u`, `wind_v` | `(8,)` each | Horizontal wind components per frame |
| `source_mask` | `(128, 128)` | Source location on the grid |

See the [HDF5 loader](datasets/gas.py) for sample indexing and the [real-sensor preprocessing script](tools/preprocess_diffusion_wave.py) for the CSV workflow.

### Split protocol

The [AVBP loader](datasets/splits.py) assigns HDF5 records to partitions before extracting sequences. Choose one `LIFT_SPLIT_POLICY` for prior pretraining, model training and evaluation.

| Policy | Assignment | Required sample attributes |
| --- | --- | --- |
| `temporal` (default) | Divide one timeline at 80% and 90% of its frame span. Keep each window wholly inside one interval, across all sensor layouts. | Integer `frame_start` and inclusive `frame_end` |
| `conditions` | Read preassigned training, validation and test labels. Each LES run and each (inlet direction modulo 360°, friction velocity) pair must belong to a single partition. | `split` (`train`, `val`, `test`), `les_run_id`, `inlet_wind_direction_deg`, `friction_velocity_m_s` |

The training cap applies after assignment. Checkpoints store the policy, frame bounds and a fingerprint of partition membership. Evaluation checks these fields against the requested data. The active sampling experiment uses the same partition function.

The separate [time-varying probe loader](datasets/time_variant_gas.py) reads `static_mean_fields` (N, 3, H, W), `dynamic_probes` (N, T, P, 3) in C/U/V order, `probe_pos` (P, 2) in [-1, 1], and per-sample string arrays `split` and `les_run_id`. The input channels are the probe mask, rasterized probe readings, and two wind components.

The [real-sensor workflow](experiments/real_sensors/train_real_sensor_field_holdout.py) splits whole releases by ID. All sensors and splits share one scale: the largest absolute background-corrected response in the training releases. The temporal sweep ranks configurations by validation RMSE. Evaluation measures held-out sensor responses.

## Train and evaluate

The [simulation configuration](configs/lift_1pct.args) and [sensor configuration](configs/real_sensors.args) are command-line argument files. Put overrides after the file argument. Run all commands from the repository root.

The simulation example uses eight-frame windows. The driver trains a diffusion prior if the specified checkpoint is missing. The backbone uses the frozen denoiser and a fixed diffusivity of 0.1. Its residual uses backward temporal differences, centered spatial differences and replicated boundary values.

```bash
export LIFT_SPLIT_POLICY=temporal
python -m experiments.simulation.run_mambano_sparse_ratios_smooth \
  @configs/lift_1pct.args \
  --data-dir "$PWD/data" --outdir "$PWD/runs/lift" \
  --viz-outdir "$PWD/runs/figures" \
  --diffusion-checkpoint "$PWD/checkpoints/best_diffusion_prior.pth"
```

Evaluate the selected checkpoint on the test split with the same HDF5 file.

```bash
python -m evaluation.eval_learned_sparse_mean_std \
  --preset ours --ratio 1pct --split test \
  --data-root "$PWD/data/avbp_structured_dataset_128_sparse_1pct.h5" \
  --checkpoint "$PWD/runs/lift/1pct/checkpoints/best_mambano_smooth_modified_1pct.pth" \
  --outdir "$PWD/runs/evaluation/1pct"
```

Both learned and interpolation models use the same per-window metrics, including SSIM with an 11 × 11 Gaussian window (σ = 1.5). Concentration predictions use the [0, 1] range. GradRMSE uses pixel differences on a common grid. For grid transfer, `GradRMSE_unit` uses spacings 1/(W − 1) and 1/(H − 1) on a unit square. Source distance is measured in pixels from the predicted peak to the annotated source mask's centroid. Empty masks are excluded from localization.

`per_sample_metrics.csv` identifies each window by record and offset. `summary_mean_std.csv` reports means and sample standard deviations across windows. The [paired comparison](evaluation/analyze_paired_performance.py) averages layouts at the same start frame when available, then computes one paired difference per independent `les_run_id`. It bootstraps those runs for 95% intervals and applies Holm correction within each test family. Missing run IDs or a single run produce descriptive statistics only.

The comparison figure defaults to test sample index 0 and the first, middle and last frames. Set `--time-indices` to a list of zero-based indices or `auto` for reference plume stages. Color limits use the 99.7th percentile of reference concentrations and the 99th percentile of absolute errors.

Preview the single-component ablations with the same prior and split. Remove `--dry-run` to train and evaluate them.

```bash
python -m experiments.ablations.run_ablation_combo_1pct --train-components --no-train-new --dry-run
```

For release experiments, supply one workbook per release in a dedicated directory. Set `--baseline-rows` to the number of pre-release calibration measurements. Preprocessing subtracts the channel backgrounds and excludes the calibration interval. The training CSV uses `experiment_id`, `time_sec`, `wind_dir_1021_vdc`, `wind_speed_1022_vdc`, and one `gas_<sensor>_rel` column per sensor. Add `--save-predictions` to the field pipeline to retain per-window predictions, targets and indices locally.

```bash
python -m tools.preprocess_diffusion_wave --data-dir "$PWD/data/releases" --outdir "$PWD/data" --baseline-rows 30
python -m experiments.real_sensors.run_real_sensor_field_pipeline \
  @configs/real_sensors.args \
  --input "$PWD/data/diffusion_wave_processed_wide.csv" \
  --outroot "$PWD/runs/field_readout"
```

## Code layout

- [train.py](train.py) and [MambaNOModule_gas.py](MambaNOModule_gas.py) implement the main training loop and LIFT backbone.
- [models/](models/) contains sensor fusion, baseline adapters, and the model registry.
- [datasets/](datasets/) contains the data loaders and simulation-data preparation scripts.
- [experiments/](experiments/) groups training and experiment drivers by research question.
- [evaluation/](evaluation/) contains metrics, aggregation, paired comparisons, and the runtime benchmark.
- [visualization/](visualization/) contains simulation figures and real-sensor plots.
- [tools/](tools/) and [tests/](tests/) contain data audits, preprocessing utilities, and targeted tests.

## Referencing an experiment

Cite the repository URL and commit hash. Record the dataset version, split policy, record counts, frame boundaries where applicable, checkpoint and training and evaluation commands.
