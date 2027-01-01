from __future__ import annotations

import argparse
import codecs
import csv
import math
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path


from evaluation.receipts import matches_evaluation

DATA_ROOT = Path("data/avbp_structured_dataset_128_sparse_1pct.h5")
OUTDIR = Path("runs/ablations")
OOM_TEXT = (
    "out of memory",
    "cuda error: out of memory",
    "cuda out of memory",
    "cublas_status_alloc_failed",
)


@dataclass(frozen=True)
class AblationSpec:
    name: str
    title: str
    algo: str = "mambano"
    use_scan: bool = True
    use_convgru: bool = True
    use_gcn: bool = True
    pde_weight: float = 0.04
    diff_weight: float = 0.02
    train: bool = True


EXISTING_ABLATIONS = [
    AblationSpec("ablation_no_pde", "w/o physics loss", pde_weight=0.0, train=False),
    AblationSpec("ablation_no_diff", "w/o diffusion prior", diff_weight=0.0, train=False),
    AblationSpec("ablation_no_gcn", "w/o GCN", use_gcn=False, train=False),
]

NEW_COMBO_ABLATIONS = [
    AblationSpec("no_physics_no_diffusion", "w/o both priors", pde_weight=0.0, diff_weight=0.0),
    AblationSpec("no_sparse_fusion", "w/o sparse fusion", algo="mambano_no_lno"),
    AblationSpec("no_scan", "w/o scan", use_scan=False),
    AblationSpec("only_scan_backbone", "scan and ConvGRU without fusion or priors",
                 algo="mambano_no_lno", pde_weight=0.0, diff_weight=0.0),
    AblationSpec("only_bottleneck_fusion", "fusion and ConvGRU without scan or priors",
                 use_scan=False, pde_weight=0.0, diff_weight=0.0),
    AblationSpec("only_2d_scan", "w/o ConvGRU", use_convgru=False),
]


def call(command: list[str], dry_run: bool, log_path: Path, attempt: int) -> tuple[int, str]:
    print("[RUN]", " ".join(command), flush=True)
    if dry_run:
        return 0, ""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["MKL_THREADING_LAYER"] = "GNU"
    env.pop("MKL_SERVICE_FORCE_INTEL", None)
    process = subprocess.Popen(
        command,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    tail = ""
    assert process.stdout is not None
    try:
        with log_path.open("a", encoding="utf-8", newline="") as log_stream:
            log_stream.write(f"\n{'=' * 100}\nattempt={attempt}\ncommand={' '.join(command)}\n")
            while True:
                chunk = process.stdout.read1(4096)
                if not chunk:
                    break
                output = decoder.decode(chunk)
                print(output, end="", flush=True)
                log_stream.write(output)
                log_stream.flush()
                tail = (tail + output.lower())[-200_000:]
            final_output = decoder.decode(b"", final=True)
            if final_output:
                print(final_output, end="", flush=True)
                log_stream.write(final_output)
                tail = (tail + final_output.lower())[-200_000:]
    except KeyboardInterrupt:
        print("\n[STOP] interrupt received; terminating training/evaluation process group", flush=True)
        if process.poll() is None:
            try:
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGTERM)
                else:
                    process.terminate()
                process.wait(timeout=10)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                if process.poll() is None:
                    if os.name == "posix":
                        os.killpg(process.pid, signal.SIGKILL)
                    else:
                        process.kill()
                    process.wait()
        raise
    return process.wait(), tail


def checkpoint_for(args: argparse.Namespace, spec: AblationSpec) -> Path:
    run_dir = args.outdir / spec.name
    run_name = f"{spec.name}_1pct"
    return run_dir / "checkpoints" / f"best_{run_name}.pth"


def latest_checkpoint_for(args: argparse.Namespace, spec: AblationSpec) -> Path:
    run_dir = args.outdir / spec.name
    run_name = f"{spec.name}_1pct"
    return run_dir / "checkpoints" / f"latest_{run_name}.pth"


def training_done_path(args: argparse.Namespace, spec: AblationSpec) -> Path:
    return args.outdir / spec.name / "TRAINING_DONE"


def eval_summary_path(args: argparse.Namespace, spec: AblationSpec) -> Path:
    return args.outdir / "_mean_std" / spec.name / "summary_mean_std.csv"


def eval_is_complete(args: argparse.Namespace, spec: AblationSpec) -> bool:
    return matches_evaluation(
        eval_summary_path(args, spec), args.data_root, checkpoint_for(args, spec),
        split=args.split, model=spec.name, algo=spec.algo, seq_len=args.seq_len, stride=args.stride,
        load_mode="strict", c_activation=args.c_activation, pde_weight=spec.pde_weight, diff_weight=spec.diff_weight,
    )


def last_logged_epoch(args: argparse.Namespace, spec: AblationSpec) -> int:
    run_name = f"{spec.name}_1pct"
    log_dir = args.outdir / spec.name / run_name
    csv_paths = [log_dir / "log.csv", *sorted(log_dir.glob("log_resume_*.csv"))]
    last_epoch = 0
    for csv_path in csv_paths:
        if not csv_path.is_file():
            continue
        try:
            with csv_path.open("r", encoding="utf-8", newline="") as stream:
                for row in csv.DictReader(stream):
                    last_epoch = max(last_epoch, int(row.get("epoch", 0)))
        except (OSError, csv.Error, TypeError, ValueError):
            continue
    return last_epoch


def print_task_state(args: argparse.Namespace, spec: AblationSpec) -> None:
    print(
        f"[State] {spec.name} "
        f"last_logged_epoch={last_logged_epoch(args, spec)} "
        f"best={'yes' if checkpoint_for(args, spec).is_file() else 'no'} "
        f"latest={'yes' if latest_checkpoint_for(args, spec).is_file() else 'no'} "
        f"training_done={'yes' if training_done_path(args, spec).is_file() else 'no'} "
        f"mean_std={'yes' if eval_is_complete(args, spec) else 'no'}",
        flush=True,
    )


def archive_existing_outputs(
    args: argparse.Namespace,
    spec: AblationSpec,
    archive_stamp: str,
) -> None:
    """Move stale outputs aside so a selected ablation can restart from epoch 1."""
    archive_root = args.outdir / "_archive" / archive_stamp
    candidates = [
        (args.outdir / spec.name, archive_root / spec.name),
        (args.outdir / "_mean_std" / spec.name, archive_root / "_mean_std" / spec.name),
    ]
    moved = False
    for source, target in candidates:
        if not source.exists():
            continue
        if args.dry_run:
            print(f"[FRESH_START][DRY_RUN] archive {source} -> {target}", flush=True)
            moved = True
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise FileExistsError(f"fresh-start archive target already exists: {target}")
        source.rename(target)
        print(f"[FRESH_START] archived {source} -> {target}", flush=True)
        moved = True
    if not moved:
        print(f"[FRESH_START] {spec.name}: no previous outputs found", flush=True)


def train_command(
    args: argparse.Namespace,
    spec: AblationSpec,
    resume_checkpoint: Path | None = None,
    batch_size: int | None = None,
    grad_accum_steps: int | None = None,
) -> list[str]:
    run_dir = args.outdir / spec.name
    run_name = f"{spec.name}_1pct"
    command = [
        sys.executable,
        "-u",
        "train.py",
        "--algo",
        spec.algo,
        "--mambano-backbone",
        "modified",
        "--grid-size",
        "128",
        "--data-root",
        str(args.data_root),
        "--epochs",
        str(args.epochs),
        "--training-samples",
        str(args.training_samples),
        "--batch-size",
        str(args.batch_size if batch_size is None else batch_size),
        "--grad-accum-steps",
        str(args.grad_accum_steps if grad_accum_steps is None else grad_accum_steps),
        "--seq_len",
        str(args.seq_len),
        "--stride",
        str(args.stride),
        "--num-workers",
        str(args.num_workers),
        "--embed-dim",
        str(args.embed_dim),
        "--depth",
        str(args.depth),
        "--lr",
        str(args.lr),
        "--weight-decay",
        str(args.weight_decay),
        "--warmup-epochs",
        str(args.warmup_epochs),
        "--pde-dx",
        str(args.pde_dx),
        "--pde-dy",
        str(args.pde_dy),
        "--pde-dt",
        str(args.pde_dt),
        "--pde-diffusivity",
        str(args.pde_diffusivity),
        "--pde-warmup",
        str(args.pde_warmup),
        "--pde-weight",
        str(spec.pde_weight),
        "--diff-start-epoch",
        str(args.diff_start_epoch),
        "--diff-warmup-epochs",
        str(args.diff_warmup_epochs),
        "--diff-weight",
        str(spec.diff_weight),
        "--diffusion-checkpoint",
        str(args.diffusion_checkpoint),
        "--src-loss-weight",
        str(args.src_loss_weight),
        "--src-gauss-sigma",
        str(args.src_gauss_sigma),
        "--grad-clip",
        str(args.grad_clip),
        "--c-activation",
        args.c_activation,
        "--loss-all-weight",
        str(args.loss_all_weight),
        "--loss-active-weight",
        str(args.loss_active_weight),
        "--loss-high-weight",
        str(args.loss_high_weight),
        "--detail-grad-weight",
        str(args.detail_grad_weight),
        "--edge-weight",
        str(args.edge_weight),
        "--range-weight",
        str(args.range_weight),
        "--active-threshold",
        str(args.active_threshold),
        "--high-threshold",
        str(args.high_threshold),
        "--best-metric",
        args.best_metric,
        "--quality-active-weight",
        str(args.quality_active_weight),
        "--early-stop-patience",
        str(args.early_stop_patience),
        "--early-stop-start-epoch",
        str(args.early_stop_start_epoch),
        "--force-progress",
        # Mean/std evaluation is performed below with the selected best checkpoint.
        # Skipping train.py's duplicate final test keeps training completion separate
        # from reporting and avoids losing a completed run to a reporting-only error.
        "--skip-final-test",
        "--outdir",
        str(run_dir),
        "--run-name",
        run_name,
        "--checkpoint-dir",
        str(run_dir / "checkpoints"),
    ]
    command.append("--use-gcn" if spec.use_gcn else "--no-use-gcn")
    command.append("--use-scan" if spec.use_scan else "--no-use-scan")
    command.append("--use-convgru" if spec.use_convgru else "--no-use-convgru")
    if spec.diff_weight == 0:
        command.append("--no-diffusion-prior")
    if resume_checkpoint is not None:
        command.extend(["--resume", str(resume_checkpoint)])
    return command


def eval_command(
    args: argparse.Namespace,
    spec: AblationSpec,
    checkpoint: Path,
    batch_size: int | None = None,
) -> list[str]:
    command = [
        sys.executable,
        "-u",
        "-m", "evaluation.eval_learned_sparse_mean_std",
        "--preset",
        "ours",
        "--model-name",
        spec.name,
        "--algo",
        spec.algo,
        "--ratio",
        "1pct",
        "--c-activation", args.c_activation,
        "--expect-pde-weight", str(spec.pde_weight),
        "--expect-diff-weight", str(spec.diff_weight),
        "--data-root",
        str(args.data_root),
        "--checkpoint",
        str(checkpoint),
        "--outdir",
        str(args.outdir / "_mean_std" / spec.name),
        "--split",
        args.split,
        "--training-samples",
        str(args.training_samples),
        "--seq-len",
        str(args.seq_len),
        "--stride",
        str(args.stride),
        "--batch-size",
        str(args.eval_batch_size if batch_size is None else batch_size),
        "--num-workers",
        str(args.eval_num_workers),
        "--embed-dim",
        str(args.embed_dim),
        "--depth",
        str(args.depth),
        "--progress-every",
        str(args.progress_every),
        "--device",
        args.device,
    ]
    command.append("--use-gcn" if spec.use_gcn else "--no-use-gcn")
    command.append("--use-scan" if spec.use_scan else "--no-use-scan")
    command.append("--use-convgru" if spec.use_convgru else "--no-use-convgru")
    return command


def selected_specs(args: argparse.Namespace) -> list[AblationSpec]:
    specs: list[AblationSpec] = []
    if args.train_components:
        specs.extend(replace(spec, train=True) for spec in EXISTING_ABLATIONS)
    elif args.eval_existing:
        specs.extend(EXISTING_ABLATIONS)
    if args.train_new:
        specs.extend(NEW_COMBO_ABLATIONS)
    if not args.only:
        return specs
    wanted = set(args.only)
    unknown = wanted - {spec.name for spec in specs}
    if unknown:
        raise ValueError(f"Unknown or disabled ablations: {sorted(unknown)}")
    return [spec for spec in specs if spec.name in wanted]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--outdir", type=Path, default=OUTDIR)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--train-components", action="store_true")
    parser.add_argument("--eval-existing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--train-new", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval-after-train", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--resume-interrupted",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="发现未完成训练的 checkpoint 时自动断点续训。",
    )
    parser.add_argument("--only", nargs="*", default=[])
    parser.add_argument(
        "--fresh-start",
        action="store_true",
        help=(
            "Archive existing outputs for every selected trainable ablation and restart "
            "from epoch 1. This disables checkpoint resume and stale-result skipping."
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--status-only", action="store_true", help="只打印任务状态，不训练也不评估。")
    parser.add_argument("--eval-only", action="store_true", help="只用现有 checkpoint 补 mean±std。")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--training-samples", type=int, default=4048)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--min-batch-size", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--eval-num-workers", type=int, default=0)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--min-eval-batch-size", type=int, default=1)
    parser.add_argument("--embed-dim", type=int, default=32)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--pde-dx", type=float, default=1.5748)
    parser.add_argument("--pde-dy", type=float, default=1.5748)
    parser.add_argument("--pde-dt", type=float, default=1.0)
    parser.add_argument("--pde-diffusivity", type=float, default=0.1)
    parser.add_argument("--pde-warmup", type=int, default=20)
    parser.add_argument("--diff-start-epoch", type=int, default=20)
    parser.add_argument("--diff-warmup-epochs", type=int, default=10)
    parser.add_argument(
        "--diffusion-checkpoint",
        type=Path,
        default=Path("checkpoints/best_diffusion_prior.pth"),
    )
    parser.add_argument("--src-loss-weight", type=float, default=0.05)
    parser.add_argument("--src-gauss-sigma", type=float, default=3.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--c-activation", default="identity", choices=["identity", "sigmoid", "softplus"])
    parser.add_argument("--loss-all-weight", type=float, default=0.35)
    parser.add_argument("--loss-active-weight", type=float, default=0.65)
    parser.add_argument("--loss-high-weight", type=float, default=0.05)
    parser.add_argument("--detail-grad-weight", type=float, default=0.05)
    parser.add_argument("--edge-weight", type=float, default=1.0)
    parser.add_argument("--range-weight", type=float, default=0.1)
    parser.add_argument("--active-threshold", type=float, default=0.005)
    parser.add_argument("--high-threshold", type=float, default=0.02)
    parser.add_argument("--best-metric", default="quality", choices=["quality", "rmse", "active_rmse", "high_rmse"])
    parser.add_argument("--quality-active-weight", type=float, default=0.5)
    parser.add_argument("--early-stop-patience", type=int, default=25)
    parser.add_argument("--early-stop-start-epoch", type=int, default=35)
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.fresh_start and (args.status_only or args.eval_only):
        raise ValueError("--fresh-start cannot be combined with --status-only or --eval-only")
    if args.fresh_start:
        args.resume_interrupted = False
        args.skip_existing = False

    if args.min_batch_size <= 0 or args.batch_size < args.min_batch_size:
        raise ValueError("training batch size configuration is invalid")
    if args.min_eval_batch_size <= 0 or args.eval_batch_size < args.min_eval_batch_size:
        raise ValueError("evaluation batch size configuration is invalid")

    if not (args.dry_run or args.status_only):
        args.outdir.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []
    specs = selected_specs(args)
    print(f"[Plan] ablations={len(specs)}", flush=True)
    archive_stamp = time.strftime("%Y%m%d_%H%M%S")
    for index, spec in enumerate(specs, start=1):
        if args.fresh_start and spec.train:
            archive_existing_outputs(args, spec, archive_stamp)
        checkpoint = checkpoint_for(args, spec)
        print(f"[Task] {index}/{len(specs)} {spec.name} | {spec.title}", flush=True)
        print_task_state(args, spec)
        if args.status_only:
            continue
        if args.skip_existing and eval_is_complete(args, spec):
            training_complete = not spec.train or training_done_path(args, spec).is_file()
            if training_complete:
                print(f"[SKIP] evaluation already complete: {eval_summary_path(args, spec)}", flush=True)
                continue
            print(
                f"[STALE] existing mean±std belongs to an incomplete training run; "
                f"training will resume before reevaluation: {eval_summary_path(args, spec)}",
                flush=True,
            )

        if args.eval_only:
            if not checkpoint.is_file():
                failures.append(f"{spec.name}: missing checkpoint {checkpoint}")
                continue
            print(f"[EVAL_ONLY] checkpoint: {checkpoint}", flush=True)
        elif spec.train:
            done_marker = training_done_path(args, spec)
            if args.skip_existing and done_marker.is_file() and checkpoint.is_file():
                print(f"[SKIP] training already complete: {checkpoint}", flush=True)
            else:
                latest_checkpoint = latest_checkpoint_for(args, spec)
                resume_checkpoint: Path | None = None
                if args.resume_interrupted:
                    if latest_checkpoint.is_file():
                        resume_checkpoint = latest_checkpoint
                    elif checkpoint.is_file():
                        resume_checkpoint = checkpoint
                if resume_checkpoint is not None:
                    print(f"[RESUME] interrupted training from: {resume_checkpoint}", flush=True)
                else:
                    print("[TRAIN] no resumable checkpoint; starting from epoch 1", flush=True)
                train_batch_size = args.batch_size
                effective_batch_size = args.batch_size * args.grad_accum_steps
                train_attempt = 0
                train_failed = False
                train_log = args.outdir / spec.name / "train_subprocess.log"
                while True:
                    train_attempt += 1
                    grad_accum_steps = max(
                        args.grad_accum_steps,
                        math.ceil(effective_batch_size / train_batch_size),
                    )
                    print(
                        f"[TRAIN_ATTEMPT] {spec.name} attempt={train_attempt} "
                        f"batch_size={train_batch_size} grad_accum_steps={grad_accum_steps} "
                        f"effective_batch={train_batch_size * grad_accum_steps}",
                        flush=True,
                    )
                    code, tail = call(
                        train_command(
                            args,
                            spec,
                            resume_checkpoint,
                            batch_size=train_batch_size,
                            grad_accum_steps=grad_accum_steps,
                        ),
                        args.dry_run,
                        train_log,
                        train_attempt,
                    )
                    if code == 0:
                        break
                    is_oom = code in (-9, 137) or any(pattern in tail for pattern in OOM_TEXT)
                    if is_oom and train_batch_size > args.min_batch_size:
                        next_batch = max(args.min_batch_size, train_batch_size // 2)
                        print(
                            f"[OOM] {spec.name} training batch_size {train_batch_size} -> {next_batch}; "
                            "next attempt resumes from the newest checkpoint",
                            flush=True,
                        )
                        train_batch_size = next_batch
                        latest_checkpoint = latest_checkpoint_for(args, spec)
                        if latest_checkpoint.is_file():
                            resume_checkpoint = latest_checkpoint
                        elif checkpoint.is_file():
                            resume_checkpoint = checkpoint
                        continue
                    failures.append(
                        f"{spec.name}: train code={code}, batch_size={train_batch_size}, log={train_log}"
                    )
                    print(f"[TASK_FAIL] training failed; log={train_log}", flush=True)
                    train_failed = True
                    break
                if train_failed:
                    continue
                if not args.dry_run:
                    if not checkpoint.is_file():
                        failures.append(f"{spec.name}: training ended without checkpoint {checkpoint}")
                        continue
                    done_marker.write_text(
                        f"checkpoint={checkpoint}\n",
                        encoding="utf-8",
                    )
                    print(f"[TRAIN_DONE] {done_marker}", flush=True)
        elif not checkpoint.is_file():
            failures.append(f"{spec.name}: missing checkpoint {checkpoint}")
            continue

        if args.eval_after_train:
            eval_batch_size = args.eval_batch_size
            eval_attempt = 0
            eval_log = args.outdir / "_mean_std" / spec.name / "eval_subprocess.log"
            while True:
                eval_attempt += 1
                print(
                    f"[EVAL_ATTEMPT] {spec.name} attempt={eval_attempt} batch_size={eval_batch_size}",
                    flush=True,
                )
                code, tail = call(
                    eval_command(args, spec, checkpoint, batch_size=eval_batch_size),
                    args.dry_run,
                    eval_log,
                    eval_attempt,
                )
                if code == 0:
                    break
                is_oom = code in (-9, 137) or any(pattern in tail for pattern in OOM_TEXT)
                if is_oom and eval_batch_size > args.min_eval_batch_size:
                    next_batch = max(args.min_eval_batch_size, eval_batch_size // 2)
                    print(
                        f"[OOM] {spec.name} evaluation batch_size {eval_batch_size} -> {next_batch}",
                        flush=True,
                    )
                    eval_batch_size = next_batch
                    continue
                failures.append(
                    f"{spec.name}: eval code={code}, batch_size={eval_batch_size}, log={eval_log}"
                )
                print(f"[TASK_FAIL] evaluation failed; log={eval_log}", flush=True)
                break

    if failures:
        failure_path = args.outdir / "ablation_failures.txt"
        failure_path.write_text("\n".join(failures) + "\n", encoding="utf-8")
        print(f"[CompletedWithFailures] failure summary: {failure_path}", flush=True)
        raise SystemExit("[FAIL] " + "；".join(failures))
    stale_failure_path = args.outdir / "ablation_failures.txt"
    if stale_failure_path.is_file():
        stale_failure_path.unlink()
        print(f"[Clean] removed stale failure summary: {stale_failure_path}", flush=True)
    print(f"[Done] ablation outputs: {args.outdir}", flush=True)


if __name__ == "__main__":
    main()
