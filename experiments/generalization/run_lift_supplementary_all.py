from __future__ import annotations

import argparse
import codecs
import json
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = Path(
    "data/avbp_structured_dataset_128_sparse_1pct.h5"
)
DEFAULT_CHECKPOINT = Path("runs/lift/1pct/checkpoints/best_mambano_smooth_modified_1pct.pth")
DEFAULT_SOURCE_SUMMARY = Path(
    "runs_avbp/paper_mean_std/1pct/ours/summary_mean_std.csv"
)


@dataclass(frozen=True)
class Stage:
    name: str
    description: str
    command: list[str]


@dataclass(frozen=True)
class StageResult:
    elapsed_seconds: float
    return_code: int
    log_path: Path | None


def format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:d}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes:d}m{secs:02d}s"
    return f"{secs:d}s"


def child_environment() -> dict[str, str]:
    env = os.environ.copy()
    env["MKL_THREADING_LAYER"] = "GNU"
    env.pop("MKL_SERVICE_FORCE_INTEL", None)
    return env


def verify_runtime_compatibility(source_data: Path) -> None:
    command = [
        sys.executable,
        "-c",
        (
            "import sys; import numpy as np; import torch; import h5py; import scipy; "
            "x=np.arange(8, dtype=np.float32); "
            "assert float(np.mean(x)) == 3.5; "
            "y=torch.from_numpy(x); assert tuple(y.shape) == (8,); "
            "f=h5py.File(sys.argv[1], 'r'); "
            "k=next(name for name in f.keys() if name.startswith('Sample_')); "
            "a=np.asarray(f[k]['full_concentration'][0], dtype=np.float32); "
            "z=torch.from_numpy(a); assert z.numel() > 0; f.close(); "
            "print('numpy='+np.__version__+' torch='+torch.__version__+"
            "' h5py='+h5py.__version__+' scipy='+scipy.__version__+"
            "' sample='+k+' shape='+str(tuple(a.shape)))"
        ),
        str(source_data),
    ]
    completed = subprocess.run(
        command,
        cwd=ROOT,
        env=child_environment(),
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if completed.returncode != 0:
        detail = completed.stdout.strip()
        raise RuntimeError(
            "NumPy/PyTorch/HDF5/SciPy runtime compatibility check failed before experiments. "
            "Repair the mamba environment as one coherent binary stack with:\n"
            f"{sys.executable} -m pip install --no-cache-dir --force-reinstall "
            "numpy==1.26.4 h5py==3.10.0 scipy==1.11.4\n"
            f"Original check output:\n{detail}"
        )
    print(f"[Runtime OK] {completed.stdout.strip()} | MKL_THREADING_LAYER=GNU", flush=True)


def heartbeat(stop: threading.Event, stage_index: int, total: int, name: str, started: float, every: int) -> None:
    while not stop.wait(every):
        print(
            f"[Heartbeat] stage={stage_index}/{total} {name} | elapsed={format_duration(time.time() - started)} "
            "| child process is alive; training epoch/sample ETA is printed by the child",
            flush=True,
        )


def terminate_process_tree(process: subprocess.Popen[bytes]) -> None:
    """Terminate the child process group created for one experiment stage."""
    if process.poll() is not None:
        return
    try:
        if os.name == "posix":
            # Let Python stage runners handle KeyboardInterrupt and stop their own children.
            os.killpg(process.pid, signal.SIGINT)
        else:
            process.terminate()
        process.wait(timeout=10)
    except ProcessLookupError:
        return
    except subprocess.TimeoutExpired:
        if process.poll() is None:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGTERM)
            else:
                process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
                process.wait()


def run_stage(
    stage: Stage,
    index: int,
    total: int,
    heartbeat_every: int,
    dry_run: bool,
    log_dir: Path,
) -> StageResult:
    print("\n" + "=" * 100, flush=True)
    print(f"[Stage] {index}/{total} {stage.name} | {stage.description}", flush=True)
    print("[RUN] " + " ".join(stage.command), flush=True)
    print("=" * 100, flush=True)
    if dry_run:
        return StageResult(0.0, 0, None)
    started = time.time()
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{index:02d}_{stage.name}.log"
    process = subprocess.Popen(
        stage.command,
        cwd=ROOT,
        env=child_environment(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    stop = threading.Event()
    monitor = threading.Thread(
        target=heartbeat,
        args=(stop, index, total, stage.name, started, heartbeat_every),
        daemon=True,
    )
    monitor.start()
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    assert process.stdout is not None
    try:
        with log_path.open("w", encoding="utf-8", newline="") as log_stream:
            log_stream.write("command=" + " ".join(stage.command) + "\n\n")
            while True:
                chunk = process.stdout.read1(4096)
                if not chunk:
                    break
                output = decoder.decode(chunk)
                print(output, end="", flush=True)
                log_stream.write(output)
                log_stream.flush()
            final_output = decoder.decode(b"", final=True)
            if final_output:
                print(final_output, end="", flush=True)
                log_stream.write(final_output)
    except KeyboardInterrupt:
        print(f"\n[STOP] interrupt received; terminating stage process group: {stage.name}", flush=True)
        terminate_process_tree(process)
        raise
    finally:
        stop.set()
        monitor.join(timeout=1.0)
    return_code = process.wait()
    elapsed = time.time() - started
    if return_code == 0:
        print(
            f"[Stage Done] {index}/{total} {stage.name} | elapsed={format_duration(elapsed)} | log={log_path}",
            flush=True,
        )
    else:
        print(
            f"[Stage Fail] {index}/{total} {stage.name} | code={return_code} | "
            f"elapsed={format_duration(elapsed)} | log={log_path}",
            flush=True,
        )
        print("[CONTINUE] 当前阶段失败，已保存日志，继续后续阶段。", flush=True)
    return StageResult(elapsed, return_code, log_path)


def build_stages(args: argparse.Namespace) -> tuple[list[Stage], list[str]]:
    py = sys.executable
    stages: list[Stage] = []
    notices: list[str] = []
    if "audit" in args.stages:
        stages.append(
            Stage(
                "dataset_audit",
                "只读检查基础、expanded、smooth及多采样率H5的来源和形状",
                [py, "-u", "tools/audit_avbp_h5_datasets.py", "--out", str(args.audit_out)],
            )
        )
    if "ablation" in args.stages:
        stages.append(
            Stage(
                "new_ablations",
                "训练/续训 Data Loss only 与 2D State Space Scan only，并计算mean±std",
                [
                    py,
                    "-u",
                    "experiments/ablations/run_ablation_combo_1pct.py",
                    "--data-root",
                    str(args.source_data),
                    "--outdir",
                    str(args.ablation_outdir),
                    "--no-eval-existing",
                    "--epochs",
                    str(args.epochs),
                    "--batch-size",
                    str(args.train_batch_size),
                    "--min-batch-size",
                    str(args.min_train_batch_size),
                    "--grad-accum-steps",
                    str(args.grad_accum_steps),
                    "--num-workers",
                    str(args.train_workers),
                    "--eval-batch-size",
                    str(args.eval_batch_size),
                    "--min-eval-batch-size",
                    str(args.min_eval_batch_size),
                    "--eval-num-workers",
                    str(args.eval_workers),
                    "--progress-every",
                    str(args.progress_every),
                    *(["--fresh-start"] if args.fresh_ablation else []),
                    "--only",
                    "no_physics_no_diffusion",
                    "only_2d_scan",
                ],
            )
        )
    if "layout" in args.stages or "generalization" in args.stages:
        stages.append(
            Stage(
                "layout_datasets",
                "从1% smooth真值生成多组随机/线性传感器布局（不重建完整场）",
                [
                    py,
                    "-u",
                    "datasets/preparation/generate_avbp_layout_generalization.py",
                    "--source",
                    str(args.source_data),
                    "--outdir",
                    str(args.generalization_outdir / "layout_datasets"),
                    "--families",
                    "random",
                    "linear",
                    "--seeds",
                    args.layout_seeds,
                    "--linear-axis",
                    args.linear_axis,
                    "--linear-lines",
                    str(args.linear_lines),
                    "--noise-rel",
                    "0.0",
                    "--noise-abs",
                    "0.0",
                    "--overwrite",
                ],
            )
        )
    if "generalization" in args.stages:
        if args.generate_resolution:
            stages.append(
                Stage(
                    "resolution_datasets",
                    "由正式128网格测试口径派生64/256多分辨率迁移测试集",
                    [
                        py,
                        "-u",
                        "datasets/preparation/generate_avbp_resolution_generalization.py",
                        "--source",
                        str(args.source_data),
                        "--outdir",
                        str(args.resolution_64.parent),
                        "--resolutions",
                        "64,256",
                        "--field-mode",
                        args.resolution_field_mode,
                        "--compression",
                        args.resolution_compression,
                        "--progress-every",
                        str(args.resolution_progress_every),
                    ],
                )
            )
            stages.append(
                Stage(
                    "resolution_dataset_audit",
                    "检查64/256 H5的样本数、场尺寸、传感器数和坐标碰撞",
                    [
                        py,
                        "-u",
                        "tools/audit_avbp_h5_datasets.py",
                        "--paths",
                        str(args.resolution_64),
                        str(args.resolution_256),
                        "--out",
                        str(args.generalization_outdir / "resolution_dataset_audit.csv"),
                    ],
                )
            )
        generalization_common = [
            py,
            "-u",
            "experiments/generalization/run_lift_generalization.py",
            "--checkpoint",
            str(args.checkpoint),
            "--source-summary",
            str(args.source_summary),
            "--source-data",
            str(args.source_data),
            "--outdir",
            str(args.generalization_outdir),
            "--layout-dir",
            str(args.generalization_outdir / "layout_datasets"),
            "--layout-seeds",
            args.layout_seeds,
            "--eval-batch-size",
            str(args.eval_batch_size),
            "--min-eval-batch-size",
            str(args.min_eval_batch_size),
            "--num-workers",
            str(args.eval_workers),
            "--progress-every",
            str(args.progress_every),
        ]
        stages.append(
            Stage(
                "fixed_weight_generalization",
                "固定1%/128/Sobol权重，一次评估采样率、随机/线性布局和64/256分辨率",
                generalization_common
                + [
                    "--axes",
                    "ratio",
                    "layout",
                    "resolution",
                    "--resolution-64",
                    str(args.resolution_64),
                    "--resolution-256",
                    str(args.resolution_256),
                ],
            )
        )
    return stages, notices


def main() -> None:
    parser = argparse.ArgumentParser(description="LIFT补充消融与零微调泛化实验总控脚本。")
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=["audit", "ablation", "layout", "generalization"],
        default=["audit", "ablation", "generalization"],
    )
    parser.add_argument("--source-data", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--source-summary", type=Path, default=DEFAULT_SOURCE_SUMMARY)
    parser.add_argument(
        "--ablation-outdir",
        type=Path,
        default=Path("runs/ablations"),
    )
    parser.add_argument(
        "--generalization-outdir",
        type=Path,
        default=Path("runs_avbp/lift_generalization"),
    )
    parser.add_argument(
        "--audit-out",
        type=Path,
        default=Path("runs_avbp/dataset_audit/avbp_h5_inventory.csv"),
    )
    parser.add_argument(
        "--resolution-64",
        type=Path,
        default=Path(
            "data/"
            "avbp_resolution_transfer_smooth_sigma1p0/"
            "avbp_structured_dataset_64_sparse_fixed164.h5"
        ),
    )
    parser.add_argument(
        "--resolution-256",
        type=Path,
        default=Path(
            "data/"
            "avbp_resolution_transfer_smooth_sigma1p0/"
            "avbp_structured_dataset_256_sparse_fixed164.h5"
        ),
    )
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument(
        "--fresh-ablation",
        action="store_true",
        help=(
            "Archive previous outputs for Data Loss only and 2D Scan only, then retrain "
            "both ablations from epoch 1."
        ),
    )
    parser.add_argument("--train-batch-size", type=int, default=8)
    parser.add_argument("--min-train-batch-size", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--train-workers", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--min-eval-batch-size", type=int, default=1)
    parser.add_argument("--eval-workers", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=64)
    parser.add_argument("--heartbeat-every", type=int, default=30)
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=Path("runs_avbp/lift_supplementary_logs"),
    )
    parser.add_argument("--layout-seeds", default="101,202,303,404,505")
    parser.add_argument("--linear-axis", choices=["horizontal", "vertical"], default="horizontal")
    parser.add_argument("--linear-lines", type=int, default=2)
    parser.add_argument(
        "--generate-resolution",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="在泛化评估前自动由128 H5派生64/256测试集。",
    )
    parser.add_argument("--resolution-field-mode", choices=["bilinear", "bicubic"], default="bilinear")
    parser.add_argument("--resolution-compression", choices=["gzip", "lzf", "none"], default="gzip")
    parser.add_argument("--resolution-progress-every", type=int, default=250)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.heartbeat_every <= 0:
        raise ValueError("--heartbeat-every必须为正整数。")
    if args.min_train_batch_size <= 0 or args.train_batch_size < args.min_train_batch_size:
        raise ValueError("training batch size configuration is invalid")
    if args.min_eval_batch_size <= 0 or args.eval_batch_size < args.min_eval_batch_size:
        raise ValueError("evaluation batch size configuration is invalid")
    if args.resolution_64.parent != args.resolution_256.parent:
        raise ValueError("64x64 and 256x256 datasets must be stored in the same directory")
    if not args.dry_run:
        required: list[tuple[str, Path]] = []
        if any(stage in args.stages for stage in ("ablation", "layout", "generalization")):
            required.append(("source data", args.source_data))
        if "generalization" in args.stages:
            required.extend(
                [
                    ("LIFT checkpoint", args.checkpoint),
                    ("source-domain summary", args.source_summary),
                ]
            )
        for label, path in required:
            if not path.is_file():
                raise FileNotFoundError(f"{label}不存在: {path}")
        if any(stage in args.stages for stage in ("ablation", "layout", "generalization")):
            verify_runtime_compatibility(args.source_data)

    stages, notices = build_stages(args)
    if not stages:
        raise ValueError("没有可运行阶段。")
    print(f"[Plan] stages={len(stages)} names={[stage.name for stage in stages]}", flush=True)
    for notice in notices:
        print(f"[NOTICE] {notice}", flush=True)

    total_started = time.time()
    durations: dict[str, float] = {}
    stage_status: dict[str, dict[str, object]] = {}
    failed_stages: list[str] = []
    for index, stage in enumerate(stages, start=1):
        result = run_stage(
            stage,
            index,
            len(stages),
            args.heartbeat_every,
            args.dry_run,
            args.log_dir,
        )
        durations[stage.name] = result.elapsed_seconds
        stage_status[stage.name] = {
            "return_code": result.return_code,
            "log_path": "" if result.log_path is None else str(result.log_path),
        }
        if result.return_code != 0:
            failed_stages.append(stage.name)
        completed = index
        overall_elapsed = time.time() - total_started
        print(
            f"[Overall] completed={completed}/{len(stages)} | elapsed={format_duration(overall_elapsed)}",
            flush=True,
        )

    manifest = args.generalization_outdir / "supplementary_run_manifest.json"
    if not args.dry_run:
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(
            json.dumps(
                {
                    "completed_at_unix": time.time(),
                    "stages": [stage.name for stage in stages],
                    "durations_seconds": durations,
                    "stage_status": stage_status,
                    "failed_stages": failed_stages,
                    "notices": notices,
                    "source_data": str(args.source_data),
                    "checkpoint": str(args.checkpoint),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    if failed_stages:
        print(
            f"[CompletedWithFailures] failed_stages={failed_stages} | manifest={manifest} | logs={args.log_dir}",
            flush=True,
        )
        raise SystemExit(1)
    print(f"[Done] all scheduled supplementary experiments completed | manifest={manifest}", flush=True)


if __name__ == "__main__":
    main()
