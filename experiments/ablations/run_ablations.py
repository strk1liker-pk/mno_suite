from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path

from datasets.paths import add_data_options, ratio_paths, require_file
from evaluation.receipts import matches_evaluation


OUTDIR = Path("runs/ablations")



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
    AblationSpec("ablation_no_pde", "w/o physics loss", pde_weight=0.0),
    AblationSpec("ablation_no_diff", "w/o diffusion prior", diff_weight=0.0),
    AblationSpec("ablation_no_gcn", "w/o GCN", use_gcn=False),
]

COMBINATION_ABLATIONS = [
    AblationSpec("no_physics_no_diffusion", "w/o both priors", pde_weight=0.0, diff_weight=0.0),
    AblationSpec("no_sparse_fusion", "w/o sparse fusion", algo="mambano_no_lno"),
    AblationSpec("no_scan", "w/o scan", use_scan=False),
    AblationSpec("only_scan_backbone", "scan and ConvGRU without fusion or priors",
                 algo="mambano_no_lno", pde_weight=0.0, diff_weight=0.0),
    AblationSpec("only_bottleneck_fusion", "fusion and ConvGRU without scan or priors",
                 use_scan=False, pde_weight=0.0, diff_weight=0.0),
    AblationSpec("only_2d_scan", "w/o ConvGRU", use_convgru=False),
]


def call(command: list[str], dry_run: bool) -> tuple[int, str]:
    print("[Run]", subprocess.list2cmdline(command), flush=True)
    if dry_run:
        return 0, ""
    result = subprocess.run(command)
    return result.returncode, f"exit code {result.returncode}"


def run_name_for(args: argparse.Namespace, spec: AblationSpec) -> str:
    return f"{spec.name}_{args.ratio.replace('.', 'p')}"



def checkpoint_for(args: argparse.Namespace, spec: AblationSpec) -> Path:
    run_dir = args.outdir / spec.name
    run_name = run_name_for(args, spec)
    return run_dir / "checkpoints" / f"best_{run_name}.pth"


def latest_checkpoint_for(args: argparse.Namespace, spec: AblationSpec) -> Path:
    run_dir = args.outdir / spec.name
    run_name = run_name_for(args, spec)
    return run_dir / "checkpoints" / f"latest_{run_name}.pth"


def eval_summary_path(args: argparse.Namespace, spec: AblationSpec) -> Path:
    return args.outdir / "_mean_std" / spec.name / "summary_mean_std.csv"


def eval_is_complete(args: argparse.Namespace, spec: AblationSpec) -> bool:
    return matches_evaluation(
        eval_summary_path(args, spec), args.data_root, checkpoint_for(args, spec),
        split=args.split, model=spec.name, algo=spec.algo, seq_len=args.seq_len, stride=args.stride,
        load_mode="strict", c_activation=args.c_activation, pde_weight=spec.pde_weight, diff_weight=spec.diff_weight,
    )


def train_command(
    args: argparse.Namespace,
    spec: AblationSpec,
    resume_checkpoint: Path | None = None,
) -> list[str]:
    run_dir = args.outdir / spec.name
    run_name = run_name_for(args, spec)
    command = [
        sys.executable,
        "-u",
        "-m", "train",
        "--algo",
        spec.algo,
        "--mambano-backbone",
        args.mambano_backbone,
        "--grid-size",
        str(args.grid_size),
        "--data-root",
        str(args.data_root),
        "--epochs",
        str(args.epochs),
        "--training-samples",
        str(args.training_samples),
        "--batch-size",
        str(args.batch_size),
        "--grad-accum-steps",
        str(args.grad_accum_steps),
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
        "--obs-consistency-weight", str(args.obs_consistency_weight),
        "--tv-weight", str(args.tv_weight),
        "--active-grad-weight", str(args.active_grad_weight),
        "--laplacian-weight", str(args.laplacian_weight),
        "--high-conc-weight", str(args.high_conc_weight),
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
        # Evaluate the selected checkpoint once with the per-window evaluator.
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
    else:
        command.extend(["--diffusion-checkpoint", str(args.diffusion_checkpoint)])
    if resume_checkpoint is not None:
        command.extend(["--resume", str(resume_checkpoint)])
    return command


def eval_command(
    args: argparse.Namespace,
    spec: AblationSpec,
    checkpoint: Path,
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
        args.ratio,
        "--grid-size", str(args.grid_size),
        "--mambano-backbone", args.mambano_backbone,
        "--active-threshold", str(args.active_threshold),
        "--high-threshold", str(args.high_threshold),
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
        str(args.eval_batch_size),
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
        specs.extend(EXISTING_ABLATIONS)
    if args.combinations:
        specs.extend(COMBINATION_ABLATIONS)
    if args.eval_only:
        specs = [replace(spec, train=False) for spec in specs]
    if not args.only:
        return specs
    wanted = set(args.only)
    unknown = wanted - {spec.name for spec in specs}
    if unknown:
        raise ValueError(f"Unknown or disabled ablations: {sorted(unknown)}")
    return [spec for spec in specs if spec.name in wanted]


def run_ablation(args: argparse.Namespace, spec: AblationSpec) -> None:
    checkpoint = checkpoint_for(args, spec)
    resume = latest_checkpoint_for(args, spec) if args.resume else None
    if not args.dry_run:
        require_file(args.data_root)
        if args.eval_after_train and eval_summary_path(args, spec).exists():
            raise FileExistsError(f"Evaluation already exists: {eval_summary_path(args, spec)}")
        if spec.train:
            run_dir = args.outdir / spec.name
            if resume:
                require_file(resume)
            elif run_dir.exists() and any(run_dir.iterdir()):
                raise FileExistsError(f"Use a fresh --outdir or --resume: {run_dir}")
            if spec.diff_weight:
                require_file(args.diffusion_checkpoint)
    if spec.train:
        code, reason = call(train_command(args, spec, resume), args.dry_run)
        if code:
            raise RuntimeError(f"Training failed: {reason}")
    if not args.dry_run:
        require_file(checkpoint)
    if args.eval_after_train:
        code, reason = call(eval_command(args, spec, checkpoint), args.dry_run)
        if code:
            raise RuntimeError(f"Evaluation failed: {reason}")
        if not args.dry_run and not eval_is_complete(args, spec):
            raise RuntimeError(f"Evaluation does not match the requested protocol: {eval_summary_path(args, spec)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate component and combined LIFT ablations.")
    add_data_options(parser)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--ratios", nargs="+", default=["1pct"],
                        choices=["0.5pct", "1pct", "2pct", "5pct", "10pct", "15pct", "20pct"])
    parser.add_argument("--outdir", type=Path, default=OUTDIR)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--train-components", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--combinations", "--train-new", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval-after-train", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--dry-run", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--eval-only", action="store_true", help="Evaluate the selected runs' best checkpoints.")
    mode.add_argument("--resume", action="store_true", help="Resume each selected run from its latest checkpoint.")
    parser.add_argument("--grid-size", type=int, default=128)
    parser.add_argument("--mambano-backbone", default="modified", choices=["stable", "modified"])
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--training-samples", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--eval-num-workers", type=int, default=0)
    parser.add_argument("--eval-batch-size", type=int, default=64)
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
    parser.add_argument("--diffusion-checkpoint", type=Path, help="Required for training with a diffusion prior.")
    parser.add_argument("--src-loss-weight", type=float, default=0.05)
    parser.add_argument("--src-gauss-sigma", type=float, default=3.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--c-activation", default="identity", choices=["identity", "sigmoid", "softplus"])
    parser.add_argument("--loss-all-weight", type=float, default=0.35)
    parser.add_argument("--loss-active-weight", type=float, default=0.65)
    parser.add_argument("--loss-high-weight", type=float, default=0.05)
    parser.add_argument("--obs-consistency-weight", type=float, default=0.0)
    parser.add_argument("--tv-weight", type=float, default=0.0)
    parser.add_argument("--active-grad-weight", type=float, default=0.0)
    parser.add_argument("--laplacian-weight", type=float, default=0.0)
    parser.add_argument("--high-conc-weight", type=float, default=0.0)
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

    if args.eval_only and not args.eval_after_train:
        parser.error("--eval-only conflicts with --no-eval-after-train")
    if min(args.batch_size, args.grad_accum_steps, args.eval_batch_size) < 1:
        parser.error("Batch sizes and gradient accumulation must be positive.")
    if len(set(args.ratios)) != len(args.ratios):
        parser.error("Ratios must be distinct.")
    specs = selected_specs(args)
    if not specs:
        parser.error("Select at least one ablation.")
    inputs = ratio_paths(args, args.ratios)
    if args.diffusion_checkpoint is None and any(spec.train and spec.diff_weight for spec in specs):
        if args.dry_run:
            args.diffusion_checkpoint = Path("<diffusion-checkpoint>")
        else:
            parser.error("Provide --diffusion-checkpoint for the selected ablations.")

    failures = []
    for ratio, path in inputs.items():
        run = argparse.Namespace(**vars(args))
        run.ratio, run.data_root = ratio, path
        if ratio != "1pct":
            run.outdir = args.outdir / ratio
        for spec in specs:
            print(f"[Ablation] {ratio}/{spec.name}: {spec.title}", flush=True)
            try:
                run_ablation(run, spec)
            except (OSError, ValueError, RuntimeError) as exc:
                failures.append(f"{ratio}/{spec.name}: {exc}")
                print(f"[Failed] {failures[-1]}", file=sys.stderr)
    if failures:
        raise SystemExit("Ablation failures:\n" + "\n".join(failures))


if __name__ == "__main__":
    main()
