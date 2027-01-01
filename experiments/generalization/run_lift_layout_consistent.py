"""Evaluate layout generalization using matched trials and one SD definition."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

from experiments.generalization.run_lift_generalization import (
    DEFAULT_CHECKPOINT, DEFAULT_SOURCE_DATA, EvalTask, METRICS,
    metric_float, parse_csv_ints, read_summary, run_task,
)


FAMILIES = ("sobol", "random", "linear")
LABELS = ("Sobol", "Random", "Uniform")


def aggregate_trials(rows: list[dict], seeds: list[int]) -> tuple[list[dict], dict]:
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("At least two distinct seeds are required.")
    aggregates = []
    plot_data = {"labels": list(LABELS)}
    for metric in METRICS:
        plot_metric = "Grad-RMSE" if metric == "Grad_RMSE" else metric
        plot_data[plot_metric] = {"mean": [], "std": []}
    for family, label in zip(FAMILIES, LABELS):
        trials = [row for row in rows if row["family"] == family]
        if sorted(row["seed"] for row in trials) != sorted(seeds):
            raise ValueError(f"Incomplete or duplicate trials: {family}")
        result = {
            "family": family, "label": label, "repeats": len(trials),
            "std_basis": "sample_SD_across_layout_test_means_ddof1",
            "layout_definition": "uniform_along_two_horizontal_lines" if family == "linear" else family,
        }
        for metric in METRICS:
            values = [row[f"{metric}_mean"] for row in trials]
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"Nonfinite means: {family}/{metric}")
            result[f"{metric}_mean"] = mean(values)
            result[f"{metric}_std"] = stdev(values)
            plot_metric = "Grad-RMSE" if metric == "Grad_RMSE" else metric
            scale = 1 if metric == "SSIM" else 1000
            plot_data[plot_metric]["mean"].append(mean(values) * scale)
            plot_data[plot_metric]["std"].append(stdev(values) * scale)
        aggregates.append(result)
    return aggregates, plot_data


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-data", type=Path, default=DEFAULT_SOURCE_DATA)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--outdir", type=Path, default=Path("runs_avbp/lift_layout_consistent"))
    parser.add_argument("--layout-seeds", type=parse_csv_ints, default=parse_csv_ints("101,202,303,404,505"))
    parser.add_argument("--training-samples", type=int, default=4048)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--min-eval-batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.split = "test"
    # Always recompute evaluations, so old summaries cannot enter a new protocol.
    args.skip_existing = False
    if len(args.layout_seeds) < 2 or len(set(args.layout_seeds)) != len(args.layout_seeds):
        raise ValueError("At least two distinct layout seeds are required for sample SD.")
    if not 0 < args.min_eval_batch_size <= args.eval_batch_size:
        raise ValueError("Invalid evaluation batch sizes.")
    if not args.source_data.is_file() or not args.checkpoint.is_file():
        raise FileNotFoundError("Source H5 or checkpoint is missing.")

    import h5py
    import torch
    from datasets.preparation.generate_avbp_layout_generalization import build_layout_file, sample_keys

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; restore GPU access before evaluation.")
    with h5py.File(args.source_data, "r") as source:
        keys = sample_keys(source)
        if not keys:
            raise ValueError("No source samples.")
        first = source[keys[0]]
        if first["full_concentration"].shape[-2:] != (128, 128) or first["sparse_coords"].shape != (164, 2):
            raise ValueError("Expected 128x128 source with 164 observations.")

    args.outdir.mkdir(parents=True, exist_ok=True)
    protocol = {
        "source": str(args.source_data.resolve()), "checkpoint": str(args.checkpoint.resolve()),
        "families": list(FAMILIES), "seeds": args.layout_seeds,
        "split": args.split, "training_samples": args.training_samples,
        "seq_len": args.seq_len, "stride": args.stride,
        "sensors": 164, "grid": [128, 128], "noise_rel": 0, "noise_abs": 0,
        "linear_axis": "horizontal", "linear_lines": 2,
        "std_basis": "sample_SD_across_layout_test_means_ddof1",
        "csv_error_units": "unscaled", "plot_json_error_units": "1e-3",
    }
    (args.outdir / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    rows = []
    reference_indices = None
    for family in FAMILIES:
        for seed in args.layout_seeds:
            name = f"layout_{family}_seed{seed}"
            path = args.outdir / "layout_datasets" / f"{name}.h5"
            build_layout_file(args.source_data, path, family, seed, "horizontal", 2, 0.0, 0.0, False)
            with h5py.File(path, "r") as target:
                if sample_keys(target) != keys:
                    raise ValueError(f"Mismatched source samples: {name}")
            task = EvalTask(name, "sensor_layout", family, path, 128, layout_seed=seed)
            run_task(args, task)
            run_dir = args.outdir / "runs" / name
            summary = read_summary(run_dir / "summary_mean_std.csv")
            with (run_dir / "per_sample_metrics.csv").open(encoding="utf-8", newline="") as stream:
                samples = list(csv.DictReader(stream))
            indices = [int(sample["sample_index"]) for sample in samples]
            if reference_indices is None:
                reference_indices = indices
            if indices != reference_indices or len(indices) != int(summary["samples"]):
                raise ValueError(f"Mismatched test samples: {name}")
            if summary["split"] != "test" or summary["sample_count_ok"] != "yes":
                raise ValueError(f"Incomplete test evaluation: {name}")
            row = {"family": family, "seed": seed, "test_samples": len(indices)}
            for metric, key in METRICS.items():
                row[f"{metric}_mean"] = metric_float(summary, key, "mean")
                row[f"{metric}_std_within_test"] = metric_float(summary, key, "std")
            rows.append(row)
            print(f"[Completed] {len(rows)}/{len(FAMILIES) * len(args.layout_seeds)} {name}", flush=True)

    aggregates, plot_data = aggregate_trials(rows, args.layout_seeds)
    write_csv(args.outdir / "layout_trials.csv", rows)
    write_csv(args.outdir / "layout_summary.csv", aggregates)
    (args.outdir / "layout_plot_data.json").write_text(json.dumps(plot_data, indent=2), encoding="utf-8")
    print(json.dumps(plot_data, indent=2), flush=True)
    print(f"[Done] Results: {args.outdir}", flush=True)


if __name__ == "__main__":
    main()
