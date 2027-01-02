"""Evaluate a fixed LIFT checkpoint across sensor ratios, layouts and grid resolutions."""
from __future__ import annotations

import argparse
import csv
import math
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from datasets.gas import validate_record
from datasets.paths import add_data_options, ratio_paths, require_file, sample_path
from datasets.preparation._fields import ordered_keys
from datasets.preparation.generate_resolutions import remap_coords
from evaluation.receipts import matches_evaluation


DEFAULT_SOURCE_DATA = Path("data/sample_1pct.h5")
DEFAULT_OUTDIR = Path("runs/generalization")
RATIO_TARGETS = ("0.5pct", "2pct", "5pct", "10pct", "15pct", "20pct")

METRICS = {
    "RMSE": "RMSE",
    "MAE": "MAE",
    "Grad_RMSE": "GradRMSE",
    "SSIM": "SSIM",
}


@dataclass(frozen=True)
class EvalTask:
    name: str
    axis: str
    condition: str
    data_root: Path
    grid_size: int
    ratio_label: str = "1pct"
    resolution_transfer: bool = False
    layout_seed: int | None = None


def parse_csv_ints(text: str) -> list[int]:
    values = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not values or min(values) < 0 or len(values) != len(set(values)):
        raise ValueError("Specify distinct nonnegative integers.")
    return values


def read_summary(path: Path) -> dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing summary: {path}")
    with path.open("r", encoding="utf-8", newline="") as stream:
        row = next(csv.DictReader(stream), None)
    if not row:
        raise ValueError(f"Empty summary: {path}")
    return row


def summary_complete(path: Path, task: EvalTask, args: argparse.Namespace) -> bool:
    return matches_evaluation(
        path, task.data_root, args.checkpoint, split=args.split, seq_len=args.seq_len, stride=args.stride,
        grid_size=task.grid_size, ratio=task.ratio_label, algo="mambano",
        load_mode="resolution_transfer" if task.resolution_transfer else "strict",
    )


def eval_command(args: argparse.Namespace, task: EvalTask) -> list[str]:
    command = [
        sys.executable,
        "-u",
        "-m",
        "evaluation.eval_learned_sparse_mean_std",
        "--preset",
        "ours",
        "--model-name",
        "LIFT",
        "--algo",
        "mambano",
        "--ratio",
        task.ratio_label,
        "--data-root",
        str(task.data_root),
        "--checkpoint",
        str(args.checkpoint),
        "--outdir",
        str(args.outdir / "runs" / task.name),
        "--split",
        args.split,
        "--grid-size",
        str(task.grid_size),
        "--training-samples",
        str(args.training_samples),
        "--seq-len",
        str(args.seq_len),
        "--stride",
        str(args.stride),
        "--batch-size",
        str(args.eval_batch_size),
        "--num-workers",
        str(args.num_workers),
        "--progress-every",
        str(args.progress_every),
        "--device",
        args.device,
    ]
    if task.resolution_transfer:
        command.append("--resolution-transfer")
    return command


def run_task(args: argparse.Namespace, task: EvalTask) -> None:
    run_dir = args.outdir / "runs" / task.name
    if run_dir.exists():
        raise FileExistsError(f"Use a fresh evaluation directory: {run_dir}")
    subprocess.run(eval_command(args, task), check=True)
    summary_path = run_dir / "summary_mean_std.csv"
    if not summary_complete(summary_path, task, args):
        raise RuntimeError(f"Missing or inconsistent evaluation receipt: {summary_path}")


def window_ids(run_dir: Path) -> list[tuple[str, ...]]:
    with (run_dir / "per_sample_metrics.csv").open(encoding="utf-8", newline="") as stream:
        return [tuple(row[k] for k in ("record", "offset", "les_run_id", "frame_start"))
                for row in csv.DictReader(stream)]


def build_tasks(args: argparse.Namespace) -> list[EvalTask]:
    tasks = []
    if "ratio" in args.axes:
        targets = args.ratio_targets
        if len(targets) != len(set(targets)) or args.source_ratio in targets:
            raise ValueError("Specify distinct target ratios different from the source.")
        paths = ratio_paths(args, targets)
        for ratio, path in paths.items():
            tasks.append(EvalTask(f"ratio_{ratio.replace('.', 'p')}", "sampling_ratio", ratio,
                                  path, args.grid_size, ratio))
    if "resolution" in args.axes:
        for size in args.resolutions:
            if size <= 1 or size == args.grid_size:
                raise ValueError("Target resolutions must exceed one and differ from the source.")
            name = args.resolution_template.format(grid_size=size)
            tasks.append(EvalTask(f"resolution_{size}", "grid_resolution", f"{size}x{size}",
                                  args.resolution_dir / name, size, args.source_ratio,
                                  resolution_transfer=True))
    if "layout" in args.axes:
        for family in ("random", "linear"):
            for seed in args.layout_seeds:
                name = args.layout_template.format(family=family, seed=seed)
                tasks.append(EvalTask(f"layout_{family}_seed{seed}", "sensor_layout", family,
                                      args.layout_dir / name, args.grid_size, args.source_ratio,
                                      layout_seed=seed))
    files = [args.source_data.resolve()] + [task.data_root.resolve() for task in tasks]
    if len(files) != len(set(files)):
        raise ValueError("Use distinct source and target files for every condition.")
    return tasks


def check_ratio(reader, label):
    expected = float(label[:-3]) / 100
    if "sparsity_ratio" in reader.attrs and not math.isclose(
        float(reader.attrs["sparsity_ratio"]), expected, rel_tol=1e-6
    ):
        raise ValueError(f"{reader.filename}: sparsity_ratio does not match {label}")


def validate_target_datasets(args: argparse.Namespace, tasks: list[EvalTask]) -> None:
    with h5py.File(args.source_data, "r") as source:
        keys = ordered_keys(source)
        check_ratio(source, args.source_ratio)
        for key in keys:
            validate_record(source[key], args.grid_size)
        for task in tasks:
            with h5py.File(require_file(task.data_root), "r") as target:
                if ordered_keys(target) != keys:
                    raise ValueError(f"{task.name}: source and target sample IDs differ")
                if task.axis != "grid_resolution":
                    check_ratio(target, task.ratio_label)
                if task.axis == "sensor_layout":
                    if (target.attrs.get("layout_family") != task.condition
                            or target.attrs.get("layout_seed") != task.layout_seed):
                        raise ValueError(f"{task.name}: layout metadata mismatch")
                for key in keys:
                    ref, sample = source[key], target[key]
                    steps, _ = validate_record(sample, task.grid_size)
                    if steps != ref["full_concentration"].shape[0]:
                        raise ValueError(f"{task.name}/{key}: sequence lengths differ")
                    for field in ("les_run_id", "frame_start", "frame_end", "split"):
                        if ref.attrs.get(field) != sample.attrs.get(field):
                            raise ValueError(f"{task.name}/{key}: {field} differs from the source")
                    if task.axis == "sensor_layout":
                        if sample["sparse_coords"].shape != ref["sparse_coords"].shape:
                            raise ValueError(f"{task.name}/{key}: sensor counts differ")
                    if task.axis == "grid_resolution":
                        mapped = remap_coords(ref["sparse_coords"][:], args.grid_size, task.grid_size)
                        if not np.array_equal(sample["sparse_coords"][:], mapped):
                            raise ValueError(f"{task.name}/{key}: sensor locations differ")
                        values = ref["sparse_values"][:].astype(np.float32)
                        if not np.array_equal(sample["sparse_values"][:], values):
                            raise ValueError(f"{task.name}/{key}: sensor readings differ")
                print(f"[Validated] {task.name} samples={len(keys)}", flush=True)


def metric_float(row: dict[str, str], summary_metric: str, suffix: str) -> float:
    key = f"{summary_metric}_{suffix}"
    if key not in row:
        raise KeyError(f"Missing summary field: {key}")
    value = float(row[key])
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite {key}: {value}")
    return value


def degradation_percent(metric: str, source: float, target: float) -> float:
    if source == 0:
        raise ZeroDivisionError(f"Cannot compute degradation for zero reference {metric}.")
    if metric == "SSIM":
        return (source - target) / source * 100.0
    return (target - source) / source * 100.0


def write_results(args: argparse.Namespace, tasks: list[EvalTask]) -> None:
    source = read_summary(args.outdir / "runs" / "source" / "summary_mean_std.csv")
    source_label = f"{args.source_ratio}|{args.grid_size}x{args.grid_size}"
    metrics = dict(METRICS)
    if any(task.axis == "grid_resolution" for task in tasks):
        del metrics["Grad_RMSE"]
        metrics["Grad_RMSE_unit"] = "GradRMSE_unit"
    raw_rows: list[dict[str, object]] = []
    for task in tasks:
        summary_path = args.outdir / "runs" / task.name / "summary_mean_std.csv"
        result = read_summary(summary_path)
        row: dict[str, object] = {
            "axis": task.axis,
            "condition": task.condition,
            "layout_seed": "" if task.layout_seed is None else task.layout_seed,
            "data_root": str(task.data_root),
            "checkpoint": str(args.checkpoint),
            "source_condition": source_label,
        }
        for report_metric, summary_metric in metrics.items():
            source_mean = metric_float(source, summary_metric, "mean")
            target_mean = metric_float(result, summary_metric, "mean")
            row[f"{report_metric}_mean"] = target_mean
            row[f"{report_metric}_std_within_test"] = metric_float(result, summary_metric, "std")
            row[f"{report_metric}_source_mean"] = source_mean
            row[f"{report_metric}_degradation_percent"] = degradation_percent(
                report_metric,
                source_mean,
                target_mean,
            )
        raw_rows.append(row)

    args.outdir.mkdir(parents=True, exist_ok=True)
    raw_path = args.outdir / "generalization_results.csv"
    with raw_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(raw_rows)

    grouped: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in raw_rows:
        grouped.setdefault((str(row["axis"]), str(row["condition"])), []).append(row)
    source_row: dict[str, object] = {
        "axis": "source_domain",
        "condition": source_label,
        "repeats": 1,
        "source_condition": source_label,
        "std_basis": "within_test_samples",
    }
    for report_metric, summary_metric in metrics.items():
        source_row[f"{report_metric}_mean"] = metric_float(source, summary_metric, "mean")
        source_row[f"{report_metric}_std"] = metric_float(source, summary_metric, "std")
        source_row[f"{report_metric}_degradation_percent_mean"] = 0.0

    aggregate_rows: list[dict[str, object]] = [source_row]
    for (axis, condition), rows in grouped.items():
        repeated_layout = axis == "sensor_layout" and len(rows) > 1
        aggregate: dict[str, object] = {
            "axis": axis,
            "condition": condition,
            "repeats": len(rows),
            "source_condition": source_label,
            "std_basis": "across_layout_repeats" if repeated_layout else "within_test_samples",
        }
        for metric in metrics:
            means = [float(row[f"{metric}_mean"]) for row in rows]
            degradations = [float(row[f"{metric}_degradation_percent"]) for row in rows]
            mean_value = sum(means) / len(means)
            aggregate[f"{metric}_mean"] = mean_value
            std_value = (
                math.sqrt(sum((value - mean_value) ** 2 for value in means) / (len(means) - 1))
                if repeated_layout else float(rows[0][f"{metric}_std_within_test"])
            )
            aggregate[f"{metric}_std"] = std_value
            aggregate[f"{metric}_degradation_percent_mean"] = sum(degradations) / len(degradations)
        aggregate_rows.append(aggregate)

    aggregate_path = args.outdir / "generalization_aggregated.csv"
    with aggregate_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(aggregate_rows[0].keys()))
        writer.writeheader()
        writer.writerows(aggregate_rows)
    print(f"[Saved] {raw_path}", flush=True)
    print(f"[Saved] {aggregate_path}", flush=True)


def ratio_label(label):
    if not re.fullmatch(r"\d+(?:\.\d+)?pct", label) or not 0 < float(label[:-3]) <= 100:
        raise argparse.ArgumentTypeError("Expected a percentage label, e.g. 0.5pct")
    return label


def add_evaluation_options(parser):
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source-ratio", type=ratio_label, default="1pct")
    parser.add_argument("--layout-seeds", type=parse_csv_ints, default="101,202,303,404,505")
    parser.add_argument("--training-samples", type=int, default=0)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=64)
    parser.add_argument("--device", default="cuda")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_evaluation_options(parser)
    add_data_options(parser)
    parser.add_argument("--axes", nargs="+", choices=["ratio", "resolution", "layout"],
                        default=["ratio", "resolution", "layout"])
    parser.add_argument("--source-data", type=Path, help="Reference HDF5; --data-root is a single ratio target.")
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--grid-size", type=int, default=128, help="Reference grid side length")
    parser.add_argument("--ratio-targets", type=ratio_label, nargs="+", default=RATIO_TARGETS)
    parser.add_argument("--layout-dir", type=Path, default=Path("data/layouts"))
    parser.add_argument("--layout-template", default="layout_{family}_seed{seed}.h5")
    parser.add_argument("--resolution-dir", type=Path, default=Path("data/resolutions"))
    parser.add_argument("--resolution-template", default="resolution_{grid_size}.h5")
    parser.add_argument("--resolutions", type=parse_csv_ints, default="64,256")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    args = parser.parse_args(argv)
    if "ratio" not in args.axes and args.data_root is not None:
        if args.source_data is not None:
            parser.error("Specify the reference only once.")
        args.source_data = args.data_root
    if args.source_data is None:
        args.source_data = sample_path(args.data_dir, args.source_ratio, args.data_template,
                                       grid_size=args.grid_size)
    if min(args.grid_size, args.seq_len, args.stride, args.eval_batch_size) < 1:
        parser.error("Grid size, sequence length, stride and batch size must be positive.")
    return args


def main() -> None:
    args = parse_args()
    require_file(args.source_data)
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Missing LIFT checkpoint: {args.checkpoint}")
    tasks = build_tasks(args)
    validate_target_datasets(args, tasks)
    args.outdir.mkdir(parents=True, exist_ok=False)
    reference = EvalTask("source", "source_domain", args.source_ratio,
                         args.source_data, args.grid_size, args.source_ratio)
    run_task(args, reference)
    expected = window_ids(args.outdir / "runs" / reference.name)
    for index, task in enumerate(tasks, start=1):
        print(f"[Task {index}/{len(tasks)}] {task.name}", flush=True)
        run_task(args, task)
        if window_ids(args.outdir / "runs" / task.name) != expected:
            raise ValueError(f"{task.name}: evaluated windows differ from the source")
    write_results(args, tasks)


if __name__ == "__main__":
    main()
