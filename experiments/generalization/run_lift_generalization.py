from __future__ import annotations

import argparse
import csv
import math
import os
import subprocess
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path

from evaluation.receipts import matches_evaluation


DATA_DIR = Path(
    "data"
)
DEFAULT_CHECKPOINT = Path("runs/lift/1pct/checkpoints/best_mambano_smooth_modified_1pct.pth")
DEFAULT_OUTDIR = Path("runs_avbp/lift_generalization")
DEFAULT_SOURCE_SUMMARY = Path(
    "runs_avbp/paper_mean_std/1pct/ours/summary_mean_std.csv"
)
DEFAULT_SOURCE_DATA = DATA_DIR / "avbp_structured_dataset_128_sparse_1pct.h5"
DEFAULT_LAYOUT_DIR = DEFAULT_OUTDIR / "layout_datasets"
DEFAULT_RESOLUTION_DIR = Path(
    "data/"
    "avbp_resolution_transfer_smooth_sigma1p0"
)

RATIO_FILES = {
    "0.5pct": "avbp_structured_dataset_128_sparse_0p5pct.h5",
    "2pct": "avbp_structured_dataset_128_sparse_2pct.h5",
    "5pct": "avbp_structured_dataset_128_sparse_5pct.h5",
    "10pct": "avbp_structured_dataset_128_sparse_10pct.h5",
    "15pct": "avbp_structured_dataset_128_sparse_15pct.h5",
    "20pct": "avbp_structured_dataset_128_sparse_20pct.h5",
}
METRICS = {
    "RMSE": "RMSE",
    "MAE": "MAE",
    "Grad_RMSE": "GradRMSE",
    "SSIM": "SSIM",
}
OOM_TEXT = (
    "out of memory",
    "cuda error: out of memory",
    "cuda out of memory",
    "cublas_status_alloc_failed",
)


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
    if not values:
        raise ValueError("整数列表不能为空。")
    return values


def read_summary(path: Path) -> dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(f"汇总文件不存在: {path}")
    with path.open("r", encoding="utf-8", newline="") as stream:
        row = next(csv.DictReader(stream), None)
    if not row:
        raise ValueError(f"汇总文件没有数据: {path}")
    return row


def summary_complete(path: Path, task: EvalTask, args: argparse.Namespace) -> bool:
    return matches_evaluation(
        path, task.data_root, args.checkpoint, split=args.split, seq_len=args.seq_len, stride=args.stride,
        grid_size=task.grid_size, ratio=task.ratio_label, algo="mambano",
        load_mode="resolution_transfer" if task.resolution_transfer else "strict",
    )


def eval_command(args: argparse.Namespace, task: EvalTask, batch_size: int) -> list[str]:
    command = [
        sys.executable,
        "-u",
        "evaluation/eval_learned_sparse_mean_std.py",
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
        str(batch_size),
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


def run_streamed(command: list[str], log_path: Path, attempt: int) -> tuple[int, str]:
    print("[RUN]", " ".join(command), flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["MKL_THREADING_LAYER"] = "GNU"
    env.pop("MKL_SERVICE_FORCE_INTEL", None)
    process = subprocess.Popen(
        command,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    tail: list[str] = []
    assert process.stdout is not None
    with log_path.open("a", encoding="utf-8", newline="") as log_stream:
        log_stream.write(f"\n{'=' * 100}\nattempt={attempt}\ncommand={' '.join(command)}\n")
        log_stream.flush()
        for line in process.stdout:
            print(line, end="", flush=True)
            log_stream.write(line)
            log_stream.flush()
            tail.append(line)
            if len(tail) > 200:
                tail.pop(0)
    return process.wait(), "".join(tail).lower()


def run_task(args: argparse.Namespace, task: EvalTask) -> None:
    summary_path = args.outdir / "runs" / task.name / "summary_mean_std.csv"
    if args.skip_existing and summary_complete(summary_path, task, args):
        print(f"[SKIP] 已完成: {task.name}", flush=True)
        return

    batch_size = args.eval_batch_size
    attempt = 0
    log_path = args.outdir / "_task_logs" / f"{task.name}.log"
    while True:
        attempt += 1
        code, tail = run_streamed(eval_command(args, task, batch_size), log_path, attempt)
        if code == 0:
            if not summary_complete(summary_path, task, args):
                raise RuntimeError(f"{task.name}退出成功但汇总文件不完整: {summary_path}")
            return
        is_oom = code in (-9, 137) or any(pattern in tail for pattern in OOM_TEXT)
        if not is_oom or batch_size <= args.min_eval_batch_size:
            raise RuntimeError(f"{task.name}评估失败，code={code}，batch_size={batch_size}")
        next_batch = max(args.min_eval_batch_size, batch_size // 2)
        if next_batch == batch_size:
            raise RuntimeError(f"{task.name}在最小batch_size={batch_size}仍然OOM。")
        print(f"[OOM] {task.name}: batch_size {batch_size} -> {next_batch}", flush=True)
        batch_size = next_batch


def build_tasks(args: argparse.Namespace) -> list[EvalTask]:
    tasks: list[EvalTask] = []
    if "ratio" in args.axes:
        for ratio in args.ratio_targets:
            if ratio not in RATIO_FILES:
                raise ValueError(f"不支持的采样率: {ratio}")
            tasks.append(
                EvalTask(
                    name=f"ratio_train1_test{ratio.replace('.', 'p')}",
                    axis="sampling_ratio",
                    condition=ratio,
                    data_root=args.data_dir / RATIO_FILES[ratio],
                    grid_size=128,
                    ratio_label=ratio,
                )
            )
    if "resolution" in args.axes:
        tasks.extend(
            [
                EvalTask(
                    name="resolution_train128_test64",
                    axis="grid_resolution",
                    condition="64x64",
                    data_root=args.resolution_64,
                    grid_size=64,
                    resolution_transfer=True,
                ),
                EvalTask(
                    name="resolution_train128_test256",
                    axis="grid_resolution",
                    condition="256x256",
                    data_root=args.resolution_256,
                    grid_size=256,
                    resolution_transfer=True,
                ),
            ]
        )
    if "layout" in args.axes:
        for family in ("random", "linear"):
            for seed in args.layout_seeds:
                tasks.append(
                    EvalTask(
                        name=f"layout_{family}_seed{seed}",
                        axis="sensor_layout",
                        condition=family,
                        data_root=args.layout_dir / f"avbp_128_1pct_{family}_seed{seed}.h5",
                        grid_size=128,
                        layout_seed=seed,
                    )
                )
    return tasks


def require_inputs(args: argparse.Namespace, tasks: list[EvalTask]) -> None:
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"LIFT 1% checkpoint不存在: {args.checkpoint}")
    read_summary(args.source_summary)
    if any(task.axis == "grid_resolution" for task in tasks) and not args.source_data.is_file():
        raise FileNotFoundError(f"source-domain H5 does not exist: {args.source_data}")


def h5_sample_keys(reader: object) -> list[str]:
    keys = [str(key) for key in reader.keys() if str(key).startswith("Sample_")]
    return sorted(keys, key=lambda key: int(key.rsplit("_", 1)[1]))


def validate_target_datasets(args: argparse.Namespace, tasks: list[EvalTask]) -> None:
    try:
        import h5py
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("运行泛化实验需要当前环境安装h5py和numpy。") from exc

    resolution_tasks = [task for task in tasks if task.axis == "grid_resolution"]
    source_reader = h5py.File(args.source_data, "r") if resolution_tasks else None
    try:
        source_keys = h5_sample_keys(source_reader) if source_reader is not None else []
        if resolution_tasks and not source_keys:
            raise ValueError(f"源域H5没有Sample_*组: {args.source_data}")

        for task in tasks:
            with h5py.File(task.data_root, "r") as target:
                keys = h5_sample_keys(target)
                if not keys:
                    raise ValueError(f"目标域H5没有Sample_*组: {task.data_root}")
                first = target[keys[0]]
                full_shape = tuple(first["full_concentration"].shape)
                if full_shape[-2:] != (task.grid_size, task.grid_size):
                    raise ValueError(
                        f"{task.name}网格不符: expected={task.grid_size}x{task.grid_size}, got={full_shape[-2:]}"
                    )

                if task.axis == "sensor_layout":
                    sensor_count = int(first["sparse_coords"].shape[0])
                    family = str(target.attrs.get("layout_family", ""))
                    seed = int(target.attrs.get("layout_seed", -1))
                    if sensor_count != 164 or family != task.condition or seed != task.layout_seed:
                        raise ValueError(
                            f"{task.name}布局元数据不符: sensors={sensor_count}, family={family}, seed={seed}"
                        )

                if task.axis == "grid_resolution":
                    if keys != source_keys:
                        raise ValueError(f"{task.name}的Sample_*集合或顺序与128x128源域不一致。")
                    scale = float(task.grid_size - 1) / 127.0
                    for key in keys:
                        source_coords = np.asarray(source_reader[key]["sparse_coords"][:], dtype=np.float64)
                        target_coords = np.asarray(target[key]["sparse_coords"][:], dtype=np.int64)
                        expected_coords = np.rint(source_coords * scale).astype(np.int64)
                        if target_coords.shape != expected_coords.shape or not np.array_equal(
                            target_coords,
                            expected_coords,
                        ):
                            raise ValueError(
                                f"{task.name}/{key}未保持与128x128源域相同的传感器物理位置和数量。"
                            )
                print(
                    f"[Validate] {task.name} samples={len(keys)} grid={task.grid_size}x{task.grid_size}",
                    flush=True,
                )
    finally:
        if source_reader is not None:
            source_reader.close()


def metric_float(row: dict[str, str], summary_metric: str, suffix: str) -> float:
    key = f"{summary_metric}_{suffix}"
    if key not in row:
        raise KeyError(f"汇总缺少字段{key}")
    value = float(row[key])
    if not math.isfinite(value):
        raise ValueError(f"字段{key}不是有限数: {value}")
    return value


def degradation_percent(metric: str, source: float, target: float) -> float:
    if source == 0:
        raise ZeroDivisionError(f"源域{metric}为0，无法计算退化率。")
    if metric == "SSIM":
        return (source - target) / source * 100.0
    return (target - source) / source * 100.0


def write_results(args: argparse.Namespace, tasks: list[EvalTask]) -> None:
    source = read_summary(args.source_summary)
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
            "source_condition": "1pct|128x128|sobol",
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
    with raw_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(raw_rows)

    grouped: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in raw_rows:
        grouped.setdefault((str(row["axis"]), str(row["condition"])), []).append(row)
    source_row: dict[str, object] = {
        "axis": "source_domain",
        "condition": "1pct|128x128|sobol",
        "repeats": 1,
        "source_condition": "1pct|128x128|sobol",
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
            "source_condition": "1pct|128x128|sobol",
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
    with aggregate_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(aggregate_rows[0].keys()))
        writer.writeheader()
        writer.writerows(aggregate_rows)
    print(f"[Saved] {raw_path}", flush=True)
    print(f"[Saved] {aggregate_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="固定1%/128/Sobol权重评估LIFT零微调泛化。")
    parser.add_argument("--axes", nargs="+", choices=["ratio", "resolution", "layout"], default=["ratio", "resolution", "layout"])
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--source-summary", type=Path, default=DEFAULT_SOURCE_SUMMARY)
    parser.add_argument("--source-data", type=Path, default=DEFAULT_SOURCE_DATA)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--ratio-targets", nargs="+", default=list(RATIO_FILES))
    parser.add_argument("--layout-dir", type=Path, default=DEFAULT_LAYOUT_DIR)
    parser.add_argument("--layout-seeds", type=parse_csv_ints, default=parse_csv_ints("101,202,303,404,505"))
    parser.add_argument(
        "--resolution-64",
        type=Path,
        default=DEFAULT_RESOLUTION_DIR / "avbp_structured_dataset_64_sparse_fixed164.h5",
    )
    parser.add_argument(
        "--resolution-256",
        type=Path,
        default=DEFAULT_RESOLUTION_DIR / "avbp_structured_dataset_256_sparse_fixed164.h5",
    )
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--training-samples", type=int, default=4048)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--min-eval-batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    if args.eval_batch_size < args.min_eval_batch_size or args.min_eval_batch_size <= 0:
        raise ValueError("batch size配置无效。")
    tasks = build_tasks(args)
    if not tasks:
        raise ValueError("没有需要执行的泛化任务。")
    require_inputs(args, tasks)
    print(f"[Plan] tasks={len(tasks)} axes={args.axes} fixed_checkpoint={args.checkpoint}", flush=True)
    failures: list[dict[str, str]] = []
    completed_tasks: list[EvalTask] = []
    for index, task in enumerate(tasks, start=1):
        print(
            f"[Task] {index}/{len(tasks)} axis={task.axis} condition={task.condition} "
            f"seed={task.layout_seed if task.layout_seed is not None else '-'}",
            flush=True,
        )
        try:
            if not task.data_root.is_file():
                raise FileNotFoundError(f"target-domain H5 does not exist: {task.data_root}")
            validate_target_datasets(args, [task])
            run_task(args, task)
            completed_tasks.append(task)
            stale_failure_log = args.outdir / "_task_logs" / f"{task.name}_failure.log"
            if stale_failure_log.is_file():
                stale_failure_log.unlink()
        except Exception as exc:
            failure_log = args.outdir / "_task_logs" / f"{task.name}_failure.log"
            failure_log.parent.mkdir(parents=True, exist_ok=True)
            failure_log.write_text(traceback.format_exc(), encoding="utf-8")
            failures.append(
                {
                    "task": task.name,
                    "axis": task.axis,
                    "condition": task.condition,
                    "error": repr(exc),
                    "log": str(failure_log),
                }
            )
            print(f"[TASK_FAIL] {task.name}: {exc} | log={failure_log}", flush=True)
            print("[CONTINUE] 跳过当前任务，继续下一个泛化任务。", flush=True)

    if completed_tasks:
        write_results(args, completed_tasks)
    if failures:
        failure_path = args.outdir / "generalization_failures.csv"
        failure_path.parent.mkdir(parents=True, exist_ok=True)
        with failure_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(failures[0]))
            writer.writeheader()
            writer.writerows(failures)
        print(f"[CompletedWithFailures] failed={len(failures)}/{len(tasks)} | {failure_path}", flush=True)
        raise SystemExit(1)
    stale_failure_path = args.outdir / "generalization_failures.csv"
    if stale_failure_path.is_file():
        stale_failure_path.unlink()
        print(f"[Clean] removed stale failure manifest: {stale_failure_path}", flush=True)
    print(f"[Done] completed={len(completed_tasks)}/{len(tasks)}", flush=True)


if __name__ == "__main__":
    main()
