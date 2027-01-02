from __future__ import annotations

import argparse
import csv
import math
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev

from datasets.paths import add_data_options, ratio_paths, require_file
from datasets.splits import check_partition, read_partition
from evaluation.receipts import matches_evaluation


OUTDIR = Path("runs/ablations/sensitivity")
DEFAULT_PDE_WEIGHT = 0.04
DEFAULT_DIFF_WEIGHT = 0.02
REPORT_METRICS = ("RMSE", "MAE", "GradRMSE", "SSIM")


def parse_float_list(text: str) -> list[float]:
    values = [float(item.strip()) for item in text.split(",") if item.strip()]
    if not values or any(not math.isfinite(value) or value < 0 for value in values):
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


def execute(command: list[str], dry_run: bool) -> None:
    print("[Run]", subprocess.list2cmdline(command), flush=True)
    if not dry_run:
        subprocess.run(command, check=True)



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
    resume: Path | None,
) -> list[str]:
    run_name = experiment.run_id
    command = [
        sys.executable, "-u", "-m", "train",
        "--algo", "mambano",
        "--mambano-backbone", "modified",
        "--grid-size", str(args.grid_size),
        "--data-root", str(args.data_root),
        "--epochs", str(args.epochs),
        "--training-samples", str(args.training_samples),
        "--batch-size", str(args.train_batch_size),
        "--grad-accum-steps", str(args.grad_accum_steps),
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
) -> list[str]:
    return [
        sys.executable, "-u", "-m", "evaluation.eval_learned_sparse_mean_std",
        "--preset", "ours",
        "--model-name", experiment.run_id,
        "--algo", "mambano",
        "--ratio", args.ratio,
        "--grid-size", str(args.grid_size),
        "--c-activation", "identity",
        "--data-root", str(args.data_root),
        "--checkpoint", str(checkpoint),
        "--outdir", str(outdir),
        "--split", args.split,
        "--training-samples", str(args.training_samples),
        "--seq-len", str(args.seq_len),
        "--stride", str(args.stride),
        "--batch-size", str(args.eval_batch_size),
        "--num-workers", str(args.eval_num_workers),
        "--embed-dim", str(args.embed_dim),
        "--depth", str(args.depth),
        "--progress-every", str(args.progress_every),
        "--device", args.device,
        "--expect-pde-weight", str(experiment.pde_weight),
        "--expect-diff-weight", str(experiment.diff_weight),
        "--use-scan", "--use-convgru",
    ]


def train_and_evaluate(args: argparse.Namespace, experiment: Experiment, index: int, total: int) -> None:
    run_dir = args.outdir / experiment.family / experiment.run_id
    eval_dir = run_dir / "mean_std"
    summary_path = eval_dir / "summary_mean_std.csv"
    best_path, latest_path = checkpoint_paths(run_dir, experiment.run_id)
    print(
        f"\n[Task {index}/{total}] family={experiment.family} condition={experiment.condition} "
        f"seed={experiment.seed} pde={experiment.pde_weight:g} diff={experiment.diff_weight:g}",
        flush=True,
    )
    resume = latest_path if args.resume and latest_path.is_file() else None
    if not args.dry_run:
        if summary_path.exists():
            raise FileExistsError(f"Evaluation already exists: {summary_path}")
        if resume is None and run_dir.exists() and any(run_dir.iterdir()):
            raise FileExistsError(f"Use a fresh --outdir or --resume: {run_dir}")
        if experiment.diffusion_checkpoint is not None:
            require_file(experiment.diffusion_checkpoint)

    execute(train_command(args, experiment, run_dir, resume), args.dry_run)
    if not args.dry_run:
        require_file(best_path)
    execute(eval_command(args, experiment, best_path, eval_dir), args.dry_run)
    if not args.dry_run and not matches_evaluation(
        summary_path, args.data_root, best_path, split=args.split, seq_len=args.seq_len,
        stride=args.stride, model=experiment.run_id, algo="mambano", c_activation="identity",
        pde_weight=experiment.pde_weight, diff_weight=experiment.diff_weight, load_mode="strict",
    ):
        raise RuntimeError(f"Evaluation does not match the requested protocol: {summary_path}")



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
    if len({exp.run_id for exp in experiments}) != len(experiments):
        raise ValueError("Each sweep condition and seed must have a distinct run ID.")
    if any(epoch < 1 for epoch in prior_epochs):
        raise ValueError("Prior checkpoint epochs must be positive.")
    return experiments


def prepare_prior(args: argparse.Namespace) -> dict[int, dict[str, float]]:
    """Use only requested snapshots, with metrics from their own checkpoint metadata."""
    epochs = parse_int_list(args.prior_epochs)
    if not args.prior_snapshots:
        latest_path = args.prior_outdir / "latest_diffusion_prior_sensitivity.pth"
        command = [
            sys.executable, "-u", "-m", "experiments.simulation.train_diffusion_prior",
            "--data-root", str(args.data_root),
            "--outdir", str(args.prior_outdir),
            "--grid-size", str(args.grid_size),
            "--training-samples", str(args.training_samples),
            "--seq_len", str(args.seq_len), "--stride", str(args.stride),
            "--best-filename", "best_diffusion_prior_sensitivity.pth",
            "--latest-filename", latest_path.name,
            "--epochs", str(max(epochs)),
            "--batch-size", str(args.prior_batch_size),
            "--num-workers", str(args.num_workers),
            "--seed", str(args.prior_seed),
            "--save-epochs", ",".join(map(str, epochs)),
            "--eval-timesteps", args.prior_eval_timesteps,
        ]
        if args.resume and latest_path.is_file():
            command.extend(["--resume", str(latest_path)])
        execute(command, args.dry_run)
    if args.dry_run:
        return {}

    import torch

    quality = {}
    partition = read_partition(args.data_root)
    for epoch in epochs:
        path = require_file(args.prior_outdir / f"diffusion_prior_epoch_{epoch:03d}.pth")
        blob = torch.load(path, map_location="cpu", weights_only=True)
        check_partition(blob, partition)
        if (blob.get("epoch"), blob.get("grid_size"), blob.get("seq_len")) != (
            epoch, args.grid_size, args.seq_len
        ) or not blob.get("state_dict"):
            raise ValueError(f"Prior checkpoint does not match the requested epoch or data shape: {path}")
        quality[epoch] = {key: float(blob[key]) for key in ("val_noise_mse", "val_x0_rmse", "val_x0_ssim")}
        if not all(math.isfinite(value) for value in quality[epoch].values()):
            raise ValueError(f"Non-finite prior metrics: {path}")
    return quality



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


def summarize(args: argparse.Namespace, experiments: list[Experiment], prior_quality: dict) -> None:
    if args.dry_run:
        print("[Summary] dry-run: no files written", flush=True)
        return
    run_rows: list[dict[str, str | int | float]] = []
    for experiment in experiments:
        run_dir = args.outdir / experiment.family / experiment.run_id
        summary_path = (
            run_dir / "mean_std" / "summary_mean_std.csv"
        )
        with summary_path.open(encoding="utf-8", newline="") as stream:
            source, = csv.DictReader(stream)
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
            row[f"{metric}_sample_mean"] = source[f"{metric}_mean"]
            row[f"{metric}_sample_std"] = source[f"{metric}_std"]
        run_rows.append(row)

    # The 1x/1x configuration is trained once, then reused as the default point
    # on both one-factor sensitivity axes.
    pde_default_rows = [
        row for row in run_rows
        if "diffusion" in args.weight_families
        and row["family"] == "weight_pde" and row["condition"] == "pde_1x"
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
        with run_path.open("x", encoding="utf-8", newline="") as stream:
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
        with aggregate_path.open("x", encoding="utf-8", newline="") as stream:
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
        help="Select one or both loss-weight families.",
    )
    add_data_options(parser)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--ratio", default="1pct", choices=["0.5pct", "1pct", "2pct", "5pct", "10pct", "15pct", "20pct"])
    parser.add_argument("--grid-size", type=int, default=128)
    parser.add_argument("--outdir", type=Path, default=OUTDIR)
    parser.add_argument("--diffusion-checkpoint", type=Path, help="Frozen prior for the loss-weight sweep.")
    prior = parser.add_mutually_exclusive_group()
    prior.add_argument("--prior-outdir", type=Path, help="Output directory for prior training.")
    prior.add_argument("--prior-snapshots", type=Path, help="Use verified epoch checkpoints instead of training a prior.")
    parser.add_argument("--multipliers", default="0,0.1,0.5,1,2,10,100")
    parser.add_argument("--prior-epochs", default="5,20,40,80,120")
    parser.add_argument("--prior-eval-timesteps", default="10,50,100,200,300")
    parser.add_argument("--seeds", default="42")
    parser.add_argument("--prior-seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--training-samples", type=int, default=0)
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
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--prior-batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--eval-num-workers", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=64)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true", help="Continue interrupted runs from their latest checkpoints.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if min(args.train_batch_size, args.prior_batch_size, args.eval_batch_size, args.grad_accum_steps) < 1:
        parser.error("Batch sizes and gradient accumulation must be positive.")
    args.data_root = ratio_paths(args, [args.ratio])[args.ratio]
    args.prior_outdir = args.prior_snapshots or args.prior_outdir or args.outdir / "prior"
    if args.dry_run and args.diffusion_checkpoint is None:
        args.diffusion_checkpoint = Path("<diffusion-checkpoint>")
    experiments = build_experiments(args)
    if not args.dry_run:
        require_file(args.data_root)
        for name in ("sensitivity_run_results.csv", "sensitivity_aggregated.csv"):
            if (args.outdir / name).exists():
                raise FileExistsError(f"Choose a fresh --outdir; output exists: {args.outdir / name}")
        if any(exp.diff_weight and exp.family != "prior_quality" for exp in experiments):
            if args.diffusion_checkpoint is None:
                parser.error("--diffusion-checkpoint is required for the selected loss weights.")
            require_file(args.diffusion_checkpoint)

    print(
        f"[Design] pde_base={DEFAULT_PDE_WEIGHT:g} diff_base={DEFAULT_DIFF_WEIGHT:g} "
        f"weight_families={args.weight_families} multipliers={parse_float_list(args.multipliers)} "
        f"prior_epochs={parse_int_list(args.prior_epochs)} "
        f"seeds={parse_int_list(args.seeds)}",
        flush=True,
    )
    started = time.monotonic()
    failures, completed = [], []
    prior_quality = {}
    if "prior-quality" in args.stages:
        try:
            prior_quality = prepare_prior(args)
        except (OSError, RuntimeError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
            failures.append(f"prior: {exc}")
            print(f"[Failed] {failures[-1]}", file=sys.stderr)
            experiments = [exp for exp in experiments if exp.family != "prior_quality"]

    for index, experiment in enumerate(experiments, 1):
        try:
            train_and_evaluate(args, experiment, index, len(experiments))
        except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
            failures.append(f"{experiment.run_id}: {exc}")
            print(f"[Failed] {failures[-1]}", file=sys.stderr)
        else:
            completed.append(experiment)
        elapsed = time.monotonic() - started
        eta = (elapsed / index) * (len(experiments) - index)
        print(f"[Progress] attempted={index}/{len(experiments)} elapsed={duration(elapsed)} eta={duration(eta)}")

    if completed:
        summarize(args, completed, prior_quality)
    if failures:
        raise SystemExit("Sensitivity failures:\n" + "\n".join(failures))


if __name__ == "__main__":
    main()
