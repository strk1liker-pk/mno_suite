from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path

from datasets.paths import add_data_options, ratio_paths, require_file

@dataclass(frozen=True)
class TrainableBaseline:
    name: str
    algo: str
    batch_size: int
    embed_dim: int = 32
    depth: int = 8


CORE_BASELINES = [
    TrainableBaseline("lmo", "lmo", batch_size=4),
    TrainableBaseline("pinn", "pinn", batch_size=16),
    TrainableBaseline("recfno", "recfno", batch_size=32),
    TrainableBaseline("lstm", "lstm", batch_size=64),
]

EXTENDED_BASELINES = [
    TrainableBaseline("pfs", "pfs", batch_size=64, embed_dim=64, depth=8),
    TrainableBaseline("unet", "unet", batch_size=32, embed_dim=48, depth=8),
    TrainableBaseline("resnet", "resnet", batch_size=16, embed_dim=64, depth=10),
    TrainableBaseline("fno", "fno", batch_size=32, embed_dim=64, depth=6),
    TrainableBaseline("deeponet", "deeponet", batch_size=32, embed_dim=128, depth=8),
    TrainableBaseline("cno", "cno", batch_size=64, embed_dim=32, depth=3),
]

METRIC_COLUMNS = {
    "quality": "val_QualityScore",
    "rmse": "val_RMSE",
    "active_rmse": "val_Active_RMSE",
    "high_rmse": "val_High_RMSE",
}


def selected_trainable_baselines(args, models):
    sizes = {}
    for item in args.batch_size_overrides:
        name, _, value = item.partition("=")
        if name not in args.trainable_baselines or not value.isdecimal() or int(value) <= 0:
            raise ValueError(f"Expected selected_model=positive_integer; got {item}")
        if name in sizes:
            raise ValueError(f"Duplicate batch size override: {name}")
        sizes[name] = int(value)
    return [
        replace(models[name], batch_size=sizes[name]) if name in sizes else models[name]
        for name in args.trainable_baselines
    ]


def best_validation(log_dir: Path, metric: str, resume: bool):
    logs = [log_dir / "log.csv"]
    if resume:
        logs.extend(sorted(log_dir.glob("log_resume_*.csv")))
    rows = []
    for path in logs:
        with path.open(encoding="utf-8", newline="") as stream:
            rows.extend(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No validation rows in {log_dir}")
    return min(rows, key=lambda row: float(row[METRIC_COLUMNS[metric]]))


def build_train_cmd(
    args: argparse.Namespace,
    data_root: Path,
    baseline: TrainableBaseline,
    outdir: Path,
    checkpoint_dir: Path,
    run_name: str,
) -> list[str]:
    command = [
        sys.executable,
        "-u",
        "-m", "train",
        "--algo",
        baseline.algo,
        "--grid-size",
        str(args.grid_size),
        "--data-root",
        str(data_root),
        "--epochs",
        str(args.epochs),
        "--training-samples",
        str(args.training_samples),
        "--batch-size",
        str(baseline.batch_size),
        "--grad-accum-steps",
        str(args.grad_accum_steps),
        "--seq_len",
        str(args.seq_len),
        "--stride",
        str(args.stride),
        "--num-workers",
        str(args.num_workers),
        "--embed-dim",
        str(baseline.embed_dim),
        "--depth",
        str(baseline.depth),
        "--lr",
        str(args.lr),
        "--weight-decay",
        str(args.weight_decay),
        "--warmup-epochs",
        str(args.warmup_epochs),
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
        "--obs-consistency-weight",
        str(args.obs_consistency_weight),
        "--tv-weight",
        str(args.tv_weight),
        "--detail-grad-weight",
        str(args.detail_grad_weight),
        "--active-grad-weight",
        str(args.active_grad_weight),
        "--laplacian-weight",
        str(args.laplacian_weight),
        "--high-conc-weight",
        str(args.high_conc_weight),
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
        "--pde-weight",
        "0",
        "--diff-weight",
        "0",
        "--no-diffusion-prior",
        "--force-progress",
        "--outdir",
        str(outdir),
        "--run-name",
        run_name,
        "--checkpoint-dir",
        str(checkpoint_dir),
    ]
    if args.skip_final_test:
        command.append("--skip-final-test")
    if args.resume:
        command.extend(["--resume", str(checkpoint_dir / f"latest_{run_name}.pth")])
    return command


def execute(command: list[str], dry_run: bool):
    print("[Run]", subprocess.list2cmdline(command), flush=True)
    if not dry_run:
        subprocess.run(command, check=True)


def run_trainable(args, inputs, baselines, root):
    rows, failures = [], []
    summary = root / f"summary_trainable_{args.best_metric}.csv"
    if not args.dry_run and summary.exists():
        raise FileExistsError(f"Choose a fresh --outdir; summary exists: {summary}")
    for ratio, data in inputs.items():
        for baseline in baselines:
            outdir = root / ratio / baseline.name
            run_name = f"{baseline.name}_{ratio.replace('.', 'p')}"
            checkpoints = outdir / "checkpoints"
            checkpoint = checkpoints / f"best_{run_name}.pth"
            command = build_train_cmd(args, data, baseline, outdir, checkpoints, run_name)
            try:
                if not args.dry_run:
                    require_file(data)
                    if args.resume:
                        require_file(checkpoints / f"latest_{run_name}.pth")
                    elif outdir.exists() and any(outdir.iterdir()):
                        raise FileExistsError(f"Use a fresh --outdir or --resume: {outdir}")
                execute(command, args.dry_run)
                if args.dry_run:
                    continue
                require_file(checkpoint)
                best = best_validation(outdir / run_name, args.best_metric, args.resume)
                rows.append({
                    "ratio": ratio, "model": baseline.name, "algo": baseline.algo,
                    "best_epoch": best["epoch"], "batch_size": baseline.batch_size,
                    "checkpoint": str(checkpoint),
                    **{k: v for k, v in best.items() if k.startswith("val_")},
                })
            except (OSError, ValueError, KeyError, csv.Error, subprocess.CalledProcessError) as exc:
                failures.append(f"{ratio}/{baseline.name}: {exc}")
                print(f"[Failed] {failures[-1]}", file=sys.stderr)
    if rows and not failures:
        with summary.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Validation summary: {summary}")
    return failures


def run_traditional(args, inputs):
    failures = []
    base_cmd = [
        sys.executable,
        "-u",
        "-m", "evaluation.eval_traditional_sparse_baselines",
        "--methods",
        "nearest",
        "linear",
        "cubic",
        "idw",
        "rbf",
        "gpr",
        "--outdir",
        str(Path(args.outdir) / "traditional"),
        "--grid-size",
        str(args.grid_size),
        "--training-samples",
        str(args.training_samples),
        "--seq-len",
        str(args.seq_len),
        "--stride",
        str(args.stride),
        "--num-workers",
        str(args.traditional_num_workers),
        "--max-samples",
        str(args.traditional_max_samples),
        "--progress-every",
        str(args.traditional_progress_every),
        "--active-threshold",
        str(args.active_threshold),
        "--high-threshold",
        str(args.high_threshold),
    ]
    for ratio, data in inputs.items():
        for split in ("val", "test"):
            cmd = base_cmd + ["--split", split, "--ratios", ratio, "--data-root", str(data)]
            try:
                if not args.dry_run:
                    require_file(data)
                execute(cmd, args.dry_run)
            except (OSError, subprocess.CalledProcessError) as exc:
                failures.append(f"traditional/{ratio}/{split}: {exc}")
                print(f"[Failed] {failures[-1]}", file=sys.stderr)
    return failures


def main(*, core=False) -> None:
    models = {item.name: item for item in (CORE_BASELINES if core else EXTENDED_BASELINES)}
    default_root = "baselines" if core else "extended_baselines"
    parser = argparse.ArgumentParser(description="Run sparse reconstruction baselines.")
    add_data_options(parser)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--outdir", type=Path, default=Path("runs/simulation") / default_root)
    parser.add_argument("--ratios", nargs="+", default=["1pct"],
                        choices=["0.5pct", "1pct", "2pct", "5pct", "10pct", "15pct", "20pct"])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume selected runs from their latest checkpoints.")
    parser.add_argument("--best-metric", choices=list(METRIC_COLUMNS), default="quality")
    parser.add_argument("--skip-final-test", action=argparse.BooleanOptionalAction, default=not core)
    parser.add_argument(
        "--trainable-baselines",
        nargs="+",
        default=list(models),
        choices=list(models),
    )
    parser.add_argument(
        "--batch-size-overrides",
        nargs="*",
        default=[],
        help="Per-model batch sizes, e.g. unet=16 fno=32.",
    )
    parser.add_argument("--run-trainable", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-traditional", action=argparse.BooleanOptionalAction, default=not core)
    parser.add_argument("--grid-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--training-samples", type=int, default=0)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--traditional-num-workers", type=int, default=0)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--src-loss-weight", type=float, default=0.05)
    parser.add_argument("--src-gauss-sigma", type=float, default=3.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--c-activation", type=str, default="identity")
    parser.add_argument("--loss-all-weight", type=float, default=0.25)
    parser.add_argument("--loss-active-weight", type=float, default=1.0)
    parser.add_argument("--loss-high-weight", type=float, default=0.25)
    parser.add_argument("--obs-consistency-weight", type=float, default=0.1)
    parser.add_argument("--tv-weight", type=float, default=0.0)
    parser.add_argument("--detail-grad-weight", type=float, default=0.03)
    parser.add_argument("--active-grad-weight", type=float, default=0.0)
    parser.add_argument("--laplacian-weight", type=float, default=0.0)
    parser.add_argument("--high-conc-weight", type=float, default=0.0)
    parser.add_argument("--edge-weight", type=float, default=0.2)
    parser.add_argument("--range-weight", type=float, default=0.05)
    parser.add_argument("--active-threshold", type=float, default=0.005)
    parser.add_argument("--high-threshold", type=float, default=0.02)
    parser.add_argument("--quality-active-weight", type=float, default=2.0)
    parser.add_argument("--early-stop-patience", type=int, default=20)
    parser.add_argument("--early-stop-start-epoch", type=int, default=40)
    parser.add_argument("--traditional-max-samples", type=int, default=0)
    parser.add_argument("--traditional-progress-every", type=int, default=10)
    if core:
        parser.set_defaults(
            grad_accum_steps=1, loss_all_weight=0.35, loss_active_weight=0.65,
            loss_high_weight=0.05, obs_consistency_weight=0.0, detail_grad_weight=0.05,
            edge_weight=1.0, range_weight=0.1, quality_active_weight=0.5,
            early_stop_start_epoch=1,
        )
    args = parser.parse_args()
    if not args.run_trainable and not args.run_traditional:
        parser.error("Select at least one baseline group.")
    if args.resume and not args.run_trainable:
        parser.error("--resume requires trainable baselines.")
    if len(set(args.ratios)) != len(args.ratios) or len(set(args.trainable_baselines)) != len(args.trainable_baselines):
        parser.error("Ratios and models must not be repeated.")
    inputs = ratio_paths(args, args.ratios)
    failures = []
    if args.run_trainable:
        baselines = selected_trainable_baselines(args, models)
        root = args.outdir if core else args.outdir / "trainable"
        failures.extend(run_trainable(args, inputs, baselines, root))
    if args.run_traditional:
        failures.extend(run_traditional(args, inputs))
    if failures:
        raise SystemExit("Baseline failures:\n" + "\n".join(failures))


if __name__ == "__main__":
    main()
