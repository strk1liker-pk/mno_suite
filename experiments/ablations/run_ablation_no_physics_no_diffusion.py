from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


DATA_DIR = Path("data")
OUTDIR = Path("runs_avbp/ablation_v2/no_physics_no_diffusion")

RATIO_FILES = {
    "0.5pct": "0p5pct",
    "1pct": "1pct",
    "2pct": "2pct",
    "5pct": "5pct",
    "10pct": "10pct",
    "15pct": "15pct",
    "20pct": "20pct",
}


def dataset_path(data_dir: Path, ratio: str) -> Path:
    return data_dir / f"avbp_structured_dataset_128_sparse_{RATIO_FILES[ratio]}.h5"


def build_train_cmd(args: argparse.Namespace, ratio: str) -> tuple[list[str], Path]:
    ratio_file = RATIO_FILES[ratio]
    data_root = dataset_path(args.data_dir, ratio)
    outdir = args.outdir / ratio
    checkpoint_dir = outdir / "checkpoints"
    run_name = f"ablation_no_physics_no_diffusion_{ratio_file}"
    command = [
        sys.executable,
        "-u",
        "train.py",
        "--algo",
        "mambano",
        "--mambano-backbone",
        args.mambano_backbone,
        "--grid-size",
        str(args.grid_size),
        "--data-root",
        str(data_root),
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
        "--pde-weight",
        "0",
        "--diff-weight",
        "0",
        "--no-diffusion-prior",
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
        "--force-progress",
        "--outdir",
        str(outdir),
        "--run-name",
        run_name,
        "--checkpoint-dir",
        str(checkpoint_dir),
    ]
    return command, checkpoint_dir / f"best_{run_name}.pth"


def run_eval_cmd(args: argparse.Namespace, ratio: str, checkpoint: Path) -> list[str]:
    return [
        sys.executable,
        "-u",
        "evaluation/eval_learned_sparse_mean_std.py",
        "--preset",
        "ours",
        "--model-name",
        "w/o_physics_diffusion",
        "--ratio",
        ratio,
        "--data-root",
        str(dataset_path(args.data_dir, ratio)),
        "--checkpoint",
        str(checkpoint),
        "--outdir",
        str(args.outdir / ratio / "test_mean_std"),
        "--split",
        "test",
        "--training-samples",
        str(args.training_samples),
        "--seq-len",
        str(args.seq_len),
        "--stride",
        str(args.stride),
        "--num-workers",
        str(args.eval_num_workers),
        "--progress-every",
        str(args.progress_every),
    ]


def call(command: list[str], dry_run: bool) -> int:
    print("[RUN]", " ".join(command), flush=True)
    if dry_run:
        return 0
    return subprocess.call(command)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ratios", nargs="+", default=["1pct"], choices=list(RATIO_FILES))
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--outdir", type=Path, default=OUTDIR)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval-after-train", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--mambano-backbone", default="modified", choices=["stable", "modified"])
    parser.add_argument("--grid-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--training-samples", type=int, default=4048)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--eval-num-workers", type=int, default=0)
    parser.add_argument("--embed-dim", type=int, default=32)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--pde-dx", type=float, default=1.5748)
    parser.add_argument("--pde-dy", type=float, default=1.5748)
    parser.add_argument("--pde-dt", type=float, default=1.0)
    parser.add_argument("--pde-diffusivity", type=float, default=0.1)
    parser.add_argument("--src-loss-weight", type=float, default=0.05)
    parser.add_argument("--src-gauss-sigma", type=float, default=3.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--c-activation", default="identity", choices=["identity", "sigmoid", "softplus"])
    parser.add_argument("--loss-all-weight", type=float, default=0.35)
    parser.add_argument("--loss-active-weight", type=float, default=0.65)
    parser.add_argument("--loss-high-weight", type=float, default=0.05)
    parser.add_argument("--obs-consistency-weight", type=float, default=0.0)
    parser.add_argument("--tv-weight", type=float, default=0.0)
    parser.add_argument("--detail-grad-weight", type=float, default=0.05)
    parser.add_argument("--active-grad-weight", type=float, default=0.0)
    parser.add_argument("--laplacian-weight", type=float, default=0.0)
    parser.add_argument("--high-conc-weight", type=float, default=0.0)
    parser.add_argument("--edge-weight", type=float, default=1.0)
    parser.add_argument("--range-weight", type=float, default=0.1)
    parser.add_argument("--active-threshold", type=float, default=0.005)
    parser.add_argument("--high-threshold", type=float, default=0.02)
    parser.add_argument("--best-metric", default="quality", choices=["quality", "rmse", "active_rmse", "high_rmse"])
    parser.add_argument("--quality-active-weight", type=float, default=0.5)
    parser.add_argument("--early-stop-patience", type=int, default=25)
    parser.add_argument("--early-stop-start-epoch", type=int, default=35)
    parser.add_argument("--progress-every", type=int, default=25)
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []
    for ratio in args.ratios:
        command, checkpoint = build_train_cmd(args, ratio)
        command_path = args.outdir / ratio / "train_command.txt"
        command_path.parent.mkdir(parents=True, exist_ok=True)
        command_text = " ".join(command) + "\n"
        reusable = args.skip_existing and checkpoint.is_file() and command_path.exists() and command_path.read_text(encoding="utf-8") == command_text
        if reusable:
            print(f"[SKIP] reuse trained ablation: {ratio} -> {checkpoint}", flush=True)
        else:
            command_path.write_text(command_text, encoding="utf-8")
            code = call(command, args.dry_run)
            if code != 0:
                failures.append(f"{ratio}: train code={code}")
                continue
            if not args.dry_run and not checkpoint.is_file():
                failures.append(f"{ratio}: missing checkpoint {checkpoint}")
                continue
        if args.eval_after_train:
            code = call(run_eval_cmd(args, ratio, checkpoint), args.dry_run)
            if code != 0:
                failures.append(f"{ratio}: eval code={code}")

    if failures:
        raise SystemExit("[FAIL] " + "；".join(failures))
    print(f"[Done] ablation outputs: {args.outdir}", flush=True)


if __name__ == "__main__":
    main()
