"""Compare sensor layouts across matched seeds and report sample SD across layout means."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

from datasets.gas import validate_record
from datasets.preparation._fields import ordered_keys
from datasets.preparation.generate_layouts import build_layout_file
from experiments.generalization.run_lift_generalization import (
    DEFAULT_SOURCE_DATA, EvalTask, METRICS, add_evaluation_options,
    metric_float, read_summary, run_task, window_ids,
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
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_evaluation_options(parser)
    parser.add_argument("--data-root", "--source-data", dest="source_data", type=Path, default=DEFAULT_SOURCE_DATA)
    parser.add_argument("--outdir", type=Path, default=Path("runs/layout_trials"))
    args = parser.parse_args()
    args.split = "test"
    if len(args.layout_seeds) < 2 or len(set(args.layout_seeds)) != len(args.layout_seeds):
        raise ValueError("At least two distinct layout seeds are required for sample SD.")
    if min(args.stride, args.seq_len, args.eval_batch_size) <= 0:
        parser.error("Stride, sequence length and batch size must be positive.")
    for path in (args.source_data, args.checkpoint):
        if not path.is_file():
            raise FileNotFoundError(f"Missing input file: {path}")

    import h5py
    import torch

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; restore GPU access before evaluation.")
    with h5py.File(args.source_data, "r") as source:
        keys = ordered_keys(source)
        first = source[keys[0]]
        _, grid = validate_record(first, None)
        count = first["sparse_coords"].shape[0]
        if count > 2 * grid:
            raise ValueError("Two horizontal lines cannot hold the requested sensor count.")

    args.outdir.mkdir(parents=True, exist_ok=False)
    protocol = {
        "source": str(args.source_data.resolve()), "checkpoint": str(args.checkpoint.resolve()),
        "families": list(FAMILIES), "seeds": args.layout_seeds,
        "split": args.split, "training_samples": args.training_samples,
        "seq_len": args.seq_len, "stride": args.stride,
        "sensors": count, "grid": [grid, grid], "noise_rel": 0, "noise_abs": 0,
        "ratio": args.source_ratio, "eval_batch_size": args.eval_batch_size,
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
            build_layout_file(args.source_data, path, family, seed, "horizontal", 2, 0.0, 0.0)
            with h5py.File(path, "r") as target:
                if ordered_keys(target) != keys:
                    raise ValueError(f"Mismatched source samples: {name}")
            task = EvalTask(name, "sensor_layout", family, path, grid, args.source_ratio, layout_seed=seed)
            run_task(args, task)
            run_dir = args.outdir / "runs" / name
            summary = read_summary(run_dir / "summary_mean_std.csv")
            indices = window_ids(run_dir)
            if not indices or len(set(indices)) != len(indices):
                raise ValueError(f"Empty or duplicate test windows: {name}")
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
