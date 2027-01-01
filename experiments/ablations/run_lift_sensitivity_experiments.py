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
from dataclasses import dataclass
from pathlib import Path

from evaluation.receipts import matches_evaluation
from statistics import mean, stdev


DATA_ROOT = Path(
    "data/avbp_structured_dataset_128_sparse_1pct.h5"
)
OUTDIR = Path("runs_avbp/lift_sensitivity")
DEFAULT_PDE_WEIGHT = 0.04
DEFAULT_DIFF_WEIGHT = 0.02
OOM_TEXT = (
    "out of memory",
    "cuda error: out of memory",
    "cuda out of memory",
    "cublas_status_alloc_failed",
)
CUDA_UNAVAILABLE_TEXT = (
    "no cuda runtime is found",
    "cuda is unavailable",
    "cuda 不可用",
    "can't initialize nvml",
    "expected u.is_cuda() to be true",
)
REPORT_METRICS = ("RMSE", "MAE", "GradRMSE", "SSIM")


class CudaUnavailableError(RuntimeError):
    """Raised when a CUDA-only sensitivity task loses access to the GPU."""


def parse_float_list(text: str) -> list[float]:
    values = [float(item.strip()) for item in text.split(",") if item.strip()]
    if not values or any(value < 0 for value in values):
        raise ValueError("multipliers must be a non-empty list of non-negative values")
    return values


def parse_int_list(text: str) -> list[int]:
    values = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not values:
        raise ValueError("expected a non-empty integer list")
    return values


def duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def multiplier_token(value: float) -> str:
    return f"{value:g}".replace(".", "p")


@dataclass(frozen=True)
class Experiment:
    family: str
    condition: str
    seed: int
    pde_weight: float
    diff_weight: float
    diffusion_checkpoint: Path | None
    prior_epoch: int | None = None
    multiplier: float | None = None

    @property
    def run_id(self) -> str:
        return f"{self.condition}_seed{self.seed}"


def stop_process(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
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


def run_streamed(command: list[str], log_path: Path, dry_run: bool) -> tuple[int, str]:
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
        with log_path.open("a", encoding="utf-8", newline="") as stream:
            stream.write(f"\n{'=' * 100}\ncommand={' '.join(command)}\n")
            while True:
                chunk = process.stdout.read1(4096)
                if not chunk:
                    break
                output = decoder.decode(chunk)
                print(output, end="", flush=True)
                stream.write(output)
                stream.flush()
                tail = (tail + output.lower())[-200_000:]
            final_output = decoder.decode(b"", final=True)
            if final_output:
                print(final_output, end="", flush=True)
                stream.write(final_output)
                tail = (tail + final_output.lower())[-200_000:]
    except KeyboardInterrupt:
        stop_process(process)
        raise
    return process.wait(), tail


def is_oom(code: int, output: str) -> bool:
    return code in (-9, 137) or any(pattern in output for pattern in OOM_TEXT)


def is_cuda_unavailable(output: str) -> bool:
    return any(pattern in output for pattern in CUDA_UNAVAILABLE_TEXT)


def cuda_probe() -> tuple[bool, str]:
    """Check CUDA in the exact Python environment used by child processes."""
    command = [
        sys.executable,
        "-c",
        (
            "import torch; "
            "ok=torch.cuda.is_available() and torch.cuda.device_count()>0; "
            "print(f'torch={torch.__version__} torch_cuda={torch.version.cuda} '"
            "f'available={torch.cuda.is_available()} devices={torch.cuda.device_count()}'); "
            "raise SystemExit(0 if ok else 2)"
        ),
    ]
    env = os.environ.copy()
    env["MKL_THREADING_LAYER"] = "GNU"
    env.pop("MKL_SERVICE_FORCE_INTEL", None)
    completed = subprocess.run(
        command,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return completed.returncode == 0, completed.stdout.strip()


def require_cuda(args: argparse.Namespace, stage: str) -> None:
    """Wait briefly for CUDA, then stop without consuming the remaining task plan."""
    if args.dry_run or not str(args.device).startswith("cuda"):
        return
    started = time.time()
    while True:
        ready, detail = cuda_probe()
        if ready:
            print(f"[CUDA Ready] stage={stage} | {detail}", flush=True)
            return
        elapsed = time.time() - started
        if elapsed >= args.cuda_wait_timeout:
            raise CudaUnavailableError(
                f"CUDA unavailable before {stage}; waited={duration(elapsed)} | {detail}"
            )
        remaining = args.cuda_wait_timeout - elapsed
        print(
            f"[CUDA Wait] stage={stage} elapsed={duration(elapsed)} "
            f"remaining={duration(remaining)} | {detail}",
            flush=True,
        )
        time.sleep(min(args.cuda_poll_interval, max(1.0, remaining)))


def checkpoint_paths(run_dir: Path, run_name: str) -> tuple[Path, Path]:
    checkpoint_dir = run_dir / "checkpoints"
    return (
        checkpoint_dir / f"best_{run_name}.pth",
        checkpoint_dir / f"latest_{run_name}.pth",
    )


def train_command(
    args: argparse.Namespace,
    experiment: Experiment,
    run_dir: Path,
    batch_size: int,
    grad_accum_steps: int,
    resume: Path | None,
) -> list[str]:
    run_name = experiment.run_id
    command = [
        sys.executable, "-u", "train.py",
        "--algo", "mambano",
        "--mambano-backbone", "modified",
        "--grid-size", "128",
        "--data-root", str(args.data_root),
        "--epochs", str(args.epochs),
        "--training-samples", str(args.training_samples),
        "--batch-size", str(batch_size),
        "--grad-accum-steps", str(grad_accum_steps),
        "--seq_len", str(args.seq_len),
        "--stride", str(args.stride),
        "--num-workers", str(args.num_workers),
        "--embed-dim", str(args.embed_dim),
        "--depth", str(args.depth),
        "--lr", str(args.lr),
        "--weight-decay", str(args.weight_decay),
        "--warmup-epochs", str(args.warmup_epochs),
        "--pde-dx", str(args.pde_dx),
        "--pde-dy", str(args.pde_dy),
        "--pde-dt", str(args.pde_dt),
        "--pde-diffusivity", str(args.pde_diffusivity),
        "--pde-warmup", str(args.pde_warmup),
        "--pde-weight", str(experiment.pde_weight),
        "--diff-start-epoch", str(args.diff_start_epoch),
        "--diff-warmup-epochs", str(args.diff_warmup_epochs),
        "--diff-weight", str(experiment.diff_weight),
        "--src-loss-weight", str(args.src_loss_weight),
        "--src-gauss-sigma", str(args.src_gauss_sigma),
        "--grad-clip", str(args.grad_clip),
        "--c-activation", "identity",
        "--loss-all-weight", "0.35",
        "--loss-active-weight", "0.65",
        "--loss-high-weight", "0.05",
        "--detail-grad-weight", "0.05",
        "--edge-weight", "1.0",
        "--range-weight", "0.1",
        "--active-threshold", "0.005",
        "--high-threshold", "0.02",
        "--best-metric", "quality",
        "--quality-active-weight", "0.5",
        "--early-stop-patience", str(args.early_stop_patience),
        "--early-stop-start-epoch", str(args.early_stop_start_epoch),
        "--seed", str(experiment.seed),
        "--use-scan", "--use-convgru", "--force-progress", "--skip-final-test",
        "--outdir", str(run_dir),
        "--run-name", run_name,
        "--checkpoint-dir", str(run_dir / "checkpoints"),
    ]
    if experiment.diff_weight <= 0:
        command.append("--no-diffusion-prior")
    else:
        if experiment.diffusion_checkpoint is None:
            raise ValueError(f"{experiment.run_id} requires a diffusion checkpoint")
        command.extend(["--diffusion-checkpoint", str(experiment.diffusion_checkpoint)])
    if resume is not None:
        command.extend(["--resume", str(resume)])
    return command


def eval_command(
    args: argparse.Namespace,
    experiment: Experiment,
    checkpoint: Path,
    outdir: Path,
    batch_size: int,
) -> list[str]:
    return [
        sys.executable, "-u", "evaluation/eval_learned_sparse_mean_std.py",
        "--preset", "ours",
        "--model-name", experiment.run_id,
        "--algo", "mambano",
        "--ratio", "1pct",
        "--data-root", str(args.data_root),
        "--checkpoint", str(checkpoint),
        "--outdir", str(outdir),
        "--split", args.split,
        "--training-samples", str(args.training_samples),
        "--seq-len", str(args.seq_len),
        "--stride", str(args.stride),
        "--batch-size", str(batch_size),
        "--num-workers", str(args.eval_num_workers),
        "--embed-dim", str(args.embed_dim),
        "--depth", str(args.depth),
        "--progress-every", str(args.progress_every),
        "--device", args.device,
        "--expect-pde-weight", str(experiment.pde_weight),
        "--expect-diff-weight", str(experiment.diff_weight),
        "--use-scan", "--use-convgru",
    ]


def train_and_evaluate(args: argparse.Namespace, experiment: Experiment, index: int, total: int) -> str | None:
    run_dir = args.outdir / experiment.family / experiment.run_id
    eval_dir = run_dir / "mean_std"
    summary_path = eval_dir / "summary_mean_std.csv"
    best_path, latest_path = checkpoint_paths(run_dir, experiment.run_id)
    training_done = run_dir / "TRAINING_DONE"

    def summary_complete():
        return matches_evaluation(
            summary_path, args.data_root, best_path, split=args.split, seq_len=args.seq_len, stride=args.stride,
            model=experiment.run_id, pde_weight=experiment.pde_weight, diff_weight=experiment.diff_weight,
            load_mode="strict",
        )

    print(
        f"\n[Task {index}/{total}] family={experiment.family} condition={experiment.condition} "
        f"seed={experiment.seed} pde={experiment.pde_weight:g} diff={experiment.diff_weight:g}",
        flush=True,
    )
    if args.skip_existing and summary_complete():
        print(f"[SKIP] complete: {summary_path}", flush=True)
        return None

    if not training_done.is_file():
        require_cuda(args, f"training {experiment.run_id}")
        batch_size = args.train_batch_size
        effective_batch = args.train_batch_size * args.grad_accum_steps
        resume = latest_path if args.resume and latest_path.is_file() else None
        attempt = 0
        while True:
            attempt += 1
            grad_accum = max(1, math.ceil(effective_batch / batch_size))
            print(
                f"[Train Attempt {attempt}] batch={batch_size} grad_accum={grad_accum} "
                f"effective_batch={batch_size * grad_accum}",
                flush=True,
            )
            code, tail = run_streamed(
                train_command(args, experiment, run_dir, batch_size, grad_accum, resume),
                run_dir / "train_subprocess.log",
                args.dry_run,
            )
            if code == 0 or args.dry_run:
                if not args.dry_run:
                    if not best_path.is_file():
                        return f"{experiment.run_id}: training ended without best checkpoint"
                    training_done.write_text(
                        f"completed_at={time.strftime('%Y-%m-%d %H:%M:%S')}\n",
                        encoding="utf-8",
                    )
                break
            if is_cuda_unavailable(tail):
                raise CudaUnavailableError(
                    f"CUDA disappeared during training {experiment.run_id}; "
                    "the latest checkpoint is preserved for --resume"
                )
            if is_oom(code, tail) and batch_size > args.min_train_batch_size:
                batch_size = max(args.min_train_batch_size, batch_size // 2)
                resume = latest_path if latest_path.is_file() else None
                print(f"[OOM] retry training with batch_size={batch_size}", flush=True)
                continue
            return f"{experiment.run_id}: training failed code={code}"
    if args.dry_run:
        return None
    if not best_path.is_file():
        return f"{experiment.run_id}: missing best checkpoint"

    eval_batch = args.eval_batch_size
    require_cuda(args, f"evaluation {experiment.run_id}")
    attempt = 0
    while True:
        attempt += 1
        print(f"[Eval Attempt {attempt}] batch={eval_batch}", flush=True)
        code, tail = run_streamed(
            eval_command(args, experiment, best_path, eval_dir, eval_batch),
            eval_dir / "eval_subprocess.log",
            args.dry_run,
        )
        if code == 0 or args.dry_run:
            break
        if is_cuda_unavailable(tail):
            raise CudaUnavailableError(
                f"CUDA disappeared during evaluation {experiment.run_id}; "
                "the trained best checkpoint is preserved"
            )
        if is_oom(code, tail) and eval_batch > args.min_eval_batch_size:
            eval_batch = max(args.min_eval_batch_size, eval_batch // 2)
            print(f"[OOM] retry evaluation with batch_size={eval_batch}", flush=True)
            continue
        return f"{experiment.run_id}: evaluation failed code={code}"
    if not args.dry_run and not summary_complete():
        return f"{experiment.run_id}: incomplete evaluation summary"
    return None


def build_experiments(args: argparse.Namespace) -> list[Experiment]:
    experiments: list[Experiment] = []
    seeds = parse_int_list(args.seeds)
    multipliers = parse_float_list(args.multipliers)
    prior_epochs = parse_int_list(args.prior_epochs)
    selected = set(args.stages)
    weight_families = set(args.weight_families)

    if "weights" in selected:
        if "pde" in weight_families:
            for multiplier in multipliers:
                token = multiplier_token(multiplier)
                for seed in seeds:
                    experiments.append(
                        Experiment(
                            family="weight_pde",
                            condition=f"pde_{token}x",
                            seed=seed,
                            pde_weight=DEFAULT_PDE_WEIGHT * multiplier,
                            diff_weight=DEFAULT_DIFF_WEIGHT,
                            diffusion_checkpoint=args.diffusion_checkpoint,
                            multiplier=multiplier,
                        )
                    )

        if "diffusion" in weight_families:
            for multiplier in multipliers:
                # In the joint sweep, the shared 1x/1x run is produced by the
                # PDE family and later reused on the diffusion axis.
                if multiplier == 1.0 and "pde" in weight_families:
                    continue
                token = multiplier_token(multiplier)
                for seed in seeds:
                    experiments.append(
                        Experiment(
                            family="weight_diffusion",
                            condition=f"diffusion_{token}x",
                            seed=seed,
                            pde_weight=DEFAULT_PDE_WEIGHT,
                            diff_weight=DEFAULT_DIFF_WEIGHT * multiplier,
                            diffusion_checkpoint=args.diffusion_checkpoint if multiplier > 0 else None,
                            multiplier=multiplier,
                        )
                    )

    if "prior-quality" in selected:
        for epoch in prior_epochs:
            checkpoint = args.prior_outdir / f"diffusion_prior_epoch_{epoch:03d}.pth"
            for seed in seeds:
                experiments.append(
                    Experiment(
                        family="prior_quality",
                        condition=f"prior_epoch_{epoch:03d}",
                        seed=seed,
                        pde_weight=DEFAULT_PDE_WEIGHT,
                        diff_weight=DEFAULT_DIFF_WEIGHT,
                        diffusion_checkpoint=checkpoint,
                        prior_epoch=epoch,
                    )
                )
    return experiments


def train_prior_if_needed(args: argparse.Namespace) -> str | None:
    if "prior-quality" not in set(args.stages):
        return None
    epochs = parse_int_list(args.prior_epochs)
    expected = [args.prior_outdir / f"diffusion_prior_epoch_{epoch:03d}.pth" for epoch in epochs]
    if all(path.is_file() for path in expected):
        print("[Prior] all requested epoch checkpoints already exist", flush=True)
        return None
    latest_path = args.prior_outdir / "latest_diffusion_prior_sensitivity.pth"
    require_cuda(args, "diffusion-prior training")
    batch_size = args.prior_batch_size
    while True:
        command = [
            sys.executable, "-u", "experiments/simulation/train_diffusion_prior_avbp.py",
            "--data-root", str(args.data_root),
            "--outdir", str(args.prior_outdir),
            "--best-filename", "best_diffusion_prior_sensitivity.pth",
            "--latest-filename", latest_path.name,
            "--epochs", str(max(epochs)),
            "--batch-size", str(batch_size),
            "--num-workers", str(args.num_workers),
            "--seed", str(args.prior_seed),
            "--save-epochs", ",".join(map(str, epochs)),
            "--eval-timesteps", args.prior_eval_timesteps,
        ]
        if args.resume and latest_path.is_file():
            command.extend(["--resume", str(latest_path)])
        code, tail = run_streamed(command, args.prior_outdir / "prior_training.log", args.dry_run)
        if code == 0 or args.dry_run:
            break
        if is_cuda_unavailable(tail):
            raise CudaUnavailableError(
                "CUDA disappeared during diffusion-prior training; "
                "the latest checkpoint is preserved for --resume"
            )
        if is_oom(code, tail) and batch_size > args.min_prior_batch_size:
            batch_size = max(args.min_prior_batch_size, batch_size // 2)
            print(f"[OOM] retry diffusion-prior training with batch_size={batch_size}", flush=True)
            continue
        return f"diffusion prior training failed code={code}, oom={is_oom(code, tail)}"
    missing = [str(path) for path in expected if not path.is_file()]
    return f"missing prior checkpoints: {missing}" if missing and not args.dry_run else None


def read_single_row(path: Path) -> dict[str, str] | None:
    try:
        with path.open("r", encoding="utf-8", newline="") as stream:
            return next(csv.DictReader(stream), None)
    except (OSError, csv.Error):
        return None


def prior_quality_by_epoch(path: Path) -> dict[int, dict[str, str]]:
    if not path.is_file():
        return {}
    try:
        with path.open("r", encoding="utf-8", newline="") as stream:
            return {int(row["epoch"]): row for row in csv.DictReader(stream)}
    except (OSError, csv.Error, KeyError, TypeError, ValueError):
        return {}


def loss_contribution_ratios(run_dir: Path, run_name: str) -> tuple[float | str, float | str]:
    csv_paths = [run_dir / run_name / "log.csv", *sorted((run_dir / run_name).glob("log_resume_*.csv"))]
    rows: list[dict[str, str]] = []
    for csv_path in csv_paths:
        if not csv_path.is_file():
            continue
        try:
            with csv_path.open("r", encoding="utf-8", newline="") as stream:
                rows.extend(csv.DictReader(stream))
        except (OSError, csv.Error):
            continue
    stable_rows = []
    for row in rows:
        try:
            if int(row["epoch"]) >= 30 and float(row["train_data_loss"]) > 0:
                stable_rows.append(row)
        except (KeyError, TypeError, ValueError):
            continue
    if not stable_rows:
        return "", ""
    tail = stable_rows[-5:]
    pde_ratio = mean(float(row["train_pde_weighted"]) / float(row["train_data_loss"]) for row in tail)
    diff_ratio = mean(float(row["train_diff_weighted"]) / float(row["train_data_loss"]) for row in tail)
    return pde_ratio, diff_ratio


def summarize(args: argparse.Namespace, experiments: list[Experiment]) -> None:
    if args.dry_run:
        print("[Summary] dry-run: no files written", flush=True)
        return
    run_rows: list[dict[str, str | int | float]] = []
    prior_quality = prior_quality_by_epoch(args.prior_outdir / "prior_quality_history.csv")
    for experiment in experiments:
        run_dir = args.outdir / experiment.family / experiment.run_id
        summary_path = (
            run_dir / "mean_std" / "summary_mean_std.csv"
        )
        source = read_single_row(summary_path)
        if not source:
            continue
        pde_ratio, diff_ratio = loss_contribution_ratios(run_dir, experiment.run_id)
        quality = prior_quality.get(experiment.prior_epoch or -1, {})
        row: dict[str, str | int | float] = {
            "family": experiment.family,
            "condition": experiment.condition,
            "seed": experiment.seed,
            "multiplier": "" if experiment.multiplier is None else experiment.multiplier,
            "prior_epoch": "" if experiment.prior_epoch is None else experiment.prior_epoch,
            "pde_weight": experiment.pde_weight,
            "diff_weight": experiment.diff_weight,
            "pde_to_data_ratio": pde_ratio,
            "diffusion_to_data_ratio": diff_ratio,
            "prior_val_noise_mse": quality.get("val_noise_mse", ""),
            "prior_val_x0_rmse": quality.get("val_x0_rmse", ""),
            "prior_val_x0_ssim": quality.get("val_x0_ssim", ""),
            "checkpoint": source.get("checkpoint", ""),
        }
        for metric in REPORT_METRICS:
            row[f"{metric}_sample_mean"] = source.get(f"{metric}_mean", "")
            row[f"{metric}_sample_std"] = source.get(f"{metric}_std", "")
        run_rows.append(row)

    # The 1x/1x configuration is trained once, then reused as the default point
    # on both one-factor sensitivity axes.
    pde_default_rows = [
        row for row in run_rows
        if row["family"] == "weight_pde" and row["condition"] == "pde_1x"
    ]
    for source in pde_default_rows:
        alias = dict(source)
        alias["family"] = "weight_diffusion"
        alias["condition"] = "diffusion_1x"
        alias["source_run"] = "reused_from_pde_1x"
        run_rows.append(alias)
    for row in run_rows:
        row.setdefault("source_run", "direct")

    args.outdir.mkdir(parents=True, exist_ok=True)
    run_path = args.outdir / "sensitivity_run_results.csv"
    if run_rows:
        with run_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(run_rows[0].keys()))
            writer.writeheader()
            writer.writerows(run_rows)

    grouped: dict[tuple[str, str], list[dict[str, str | int | float]]] = {}
    for row in run_rows:
        grouped.setdefault((str(row["family"]), str(row["condition"])), []).append(row)
    aggregate_rows: list[dict[str, str | int | float]] = []
    for (family, condition), rows in grouped.items():
        aggregate: dict[str, str | int | float] = {
            "family": family,
            "condition": condition,
            "training_seeds": len(rows),
            "multiplier": rows[0]["multiplier"],
            "prior_epoch": rows[0]["prior_epoch"],
            "pde_weight": rows[0]["pde_weight"],
            "diff_weight": rows[0]["diff_weight"],
            "pde_to_data_ratio_mean": mean(
                float(row["pde_to_data_ratio"]) for row in rows if row["pde_to_data_ratio"] != ""
            ) if any(row["pde_to_data_ratio"] != "" for row in rows) else "",
            "diffusion_to_data_ratio_mean": mean(
                float(row["diffusion_to_data_ratio"]) for row in rows if row["diffusion_to_data_ratio"] != ""
            ) if any(row["diffusion_to_data_ratio"] != "" for row in rows) else "",
            "prior_val_noise_mse": rows[0]["prior_val_noise_mse"],
            "prior_val_x0_rmse": rows[0]["prior_val_x0_rmse"],
            "prior_val_x0_ssim": rows[0]["prior_val_x0_ssim"],
        }
        for metric in REPORT_METRICS:
            values = [float(row[f"{metric}_sample_mean"]) for row in rows]
            aggregate[f"{metric}_seed_mean"] = mean(values)
            aggregate[f"{metric}_seed_std"] = stdev(values) if len(values) > 1 else 0.0
            aggregate[f"{metric}_mean_sample_std"] = mean(
                float(row[f"{metric}_sample_std"]) for row in rows
            )
        aggregate_rows.append(aggregate)
    aggregate_path = args.outdir / "sensitivity_aggregated.csv"
    if aggregate_rows:
        with aggregate_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(aggregate_rows[0].keys()))
            writer.writeheader()
            writer.writerows(aggregate_rows)
    print(f"[Summary] runs={run_path} aggregated={aggregate_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="LIFT loss-weight and diffusion-prior-quality sensitivity runner.")
    parser.add_argument("--stages", nargs="+", choices=["weights", "prior-quality"], default=["weights", "prior-quality"])
    parser.add_argument(
        "--weight-families",
        nargs="+",
        choices=["pde", "diffusion"],
        default=["pde", "diffusion"],
        help="在 weights 阶段选择要运行的权重族；可仅指定 diffusion，避免重跑 PDE。",
    )
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--outdir", type=Path, default=OUTDIR)
    parser.add_argument("--diffusion-checkpoint", type=Path, default=Path("checkpoints/best_diffusion_prior.pth"))
    parser.add_argument("--prior-outdir", type=Path, default=Path("diffusion_checkpoints/sensitivity_epochs"))
    parser.add_argument("--multipliers", default="0,0.1,0.5,1,2,10,100")
    parser.add_argument("--prior-epochs", default="5,20,40,80,120")
    parser.add_argument("--prior-eval-timesteps", default="10,50,100,200,300")
    parser.add_argument("--seeds", default="42")
    parser.add_argument("--prior-seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--training-samples", type=int, default=4048)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--embed-dim", type=int, default=32)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--pde-dx", type=float, default=1.5748)
    parser.add_argument("--pde-dy", type=float, default=1.5748)
    parser.add_argument("--pde-dt", type=float, default=1.0)
    parser.add_argument("--pde-diffusivity", type=float, default=0.1)
    parser.add_argument("--pde-warmup", type=int, default=20)
    parser.add_argument("--diff-start-epoch", type=int, default=20)
    parser.add_argument("--diff-warmup-epochs", type=int, default=10)
    parser.add_argument("--src-loss-weight", type=float, default=0.05)
    parser.add_argument("--src-gauss-sigma", type=float, default=3.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--early-stop-patience", type=int, default=25)
    parser.add_argument("--early-stop-start-epoch", type=int, default=35)
    parser.add_argument("--train-batch-size", type=int, default=2)
    parser.add_argument("--min-train-batch-size", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--prior-batch-size", type=int, default=8)
    parser.add_argument("--min-prior-batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--min-eval-batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--eval-num-workers", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=64)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--cuda-wait-timeout",
        type=float,
        default=0.0,
        help="CUDA不可用时最长等待秒数；0表示立即保留进度并停止。",
    )
    parser.add_argument(
        "--cuda-poll-interval",
        type=float,
        default=30.0,
        help="等待CUDA恢复时的轮询间隔秒数。",
    )
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if (
        args.train_batch_size < args.min_train_batch_size
        or args.prior_batch_size < args.min_prior_batch_size
        or args.eval_batch_size < args.min_eval_batch_size
    ):
        raise ValueError("initial batch size must be >= minimum batch size")
    if args.cuda_wait_timeout < 0 or args.cuda_poll_interval <= 0:
        raise ValueError("cuda wait timeout must be >= 0 and poll interval must be > 0")
    required = [("data", args.data_root)]
    if "weights" in set(args.stages):
        required.append(("diffusion checkpoint", args.diffusion_checkpoint))
    missing = [f"{label}: {path}" for label, path in required if not path.is_file()]
    if missing and not args.dry_run:
        raise FileNotFoundError("missing inputs:\n" + "\n".join(missing))

    print(
        f"[Design] pde_base={DEFAULT_PDE_WEIGHT:g} diff_base={DEFAULT_DIFF_WEIGHT:g} "
        f"weight_families={args.weight_families} multipliers={parse_float_list(args.multipliers)} "
        f"prior_epochs={parse_int_list(args.prior_epochs)} "
        f"seeds={parse_int_list(args.seeds)}",
        flush=True,
    )
    failure_path = args.outdir / "sensitivity_failures.txt"
    interrupted_path = args.outdir / "CUDA_INTERRUPTED.txt"
    if not args.dry_run:
        failure_path.unlink(missing_ok=True)
        interrupted_path.unlink(missing_ok=True)
    failures: list[str] = []
    experiments = build_experiments(args)
    started = time.time()
    try:
        require_cuda(args, "sensitivity-run startup")
        prior_failure = train_prior_if_needed(args)
        if prior_failure:
            failures.append(prior_failure)
            print(f"[Prior Failure] {prior_failure}", flush=True)
            experiments = [experiment for experiment in experiments if experiment.family != "prior_quality"]

        for index, experiment in enumerate(experiments, 1):
            task_started = time.time()
            failure = train_and_evaluate(args, experiment, index, len(experiments))
            elapsed = time.time() - started
            mean_task = elapsed / index
            eta = mean_task * (len(experiments) - index)
            print(
                f"[Progress] completed={index}/{len(experiments)} task={duration(time.time() - task_started)} "
                f"elapsed={duration(elapsed)} eta={duration(eta)}",
                flush=True,
            )
            if failure:
                failures.append(failure)
                print(f"[CONTINUE] {failure}", flush=True)
    except CudaUnavailableError as exc:
        message = (
            f"interrupted_at={time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"reason={exc}\n"
            "action=restore GPU access and rerun the same command; completed summaries and latest checkpoints will be reused\n"
        )
        interrupted_path.parent.mkdir(parents=True, exist_ok=True)
        interrupted_path.write_text(message, encoding="utf-8")
        print(f"[CUDA Interrupted] {exc}", flush=True)
        print("[Resume] GPU恢复后重跑同一命令；已完成结果和latest checkpoint会自动复用。", flush=True)
        print(f"[State] {interrupted_path}", flush=True)
        raise SystemExit(75)

    summarize(args, experiments)
    if failures:
        failure_path.parent.mkdir(parents=True, exist_ok=True)
        failure_path.write_text("\n".join(failures) + "\n", encoding="utf-8")
        print(f"[CompletedWithFailures] {len(failures)} failures: {failure_path}", flush=True)
        raise SystemExit(1)
    print(f"[Done] all sensitivity experiments completed in {duration(time.time() - started)}", flush=True)


if __name__ == "__main__":
    main()
