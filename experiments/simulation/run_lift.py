"""Train LIFT at one or more sampling ratios, with a shared frozen prior."""

import argparse
import shlex
import subprocess
import sys
from importlib import import_module
from pathlib import Path

from datasets.paths import add_data_options, ratio_paths, require_file


def build_base_cmd(args: argparse.Namespace) -> list[str]:
    return [
        sys.executable, "-u", "-m", "train",
        "--algo", "mambano",
        "--mambano-backbone", args.mambano_backbone,
        "--grid-size", str(args.grid_size),
        "--epochs", str(args.epochs),
        "--training-samples", str(args.training_samples),
        "--batch-size", str(args.batch_size),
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
        "--pde-weight", str(args.pde_weight),
        "--diff-start-epoch", str(args.diff_start_epoch),
        "--diff-warmup-epochs", str(args.diff_warmup_epochs),
        "--diff-weight", str(args.diff_weight),
        "--diffusion-checkpoint", str(args.diffusion_checkpoint),
        "--src-loss-weight", str(args.src_loss_weight),
        "--src-gauss-sigma", str(args.src_gauss_sigma),
        "--grad-clip", str(args.grad_clip),
        "--c-activation", args.c_activation,
        "--loss-all-weight", str(args.loss_all_weight),
        "--loss-active-weight", str(args.loss_active_weight),
        "--loss-high-weight", str(args.loss_high_weight),
        "--obs-consistency-weight", str(args.obs_consistency_weight),
        "--tv-weight", str(args.tv_weight),
        "--detail-grad-weight", str(args.detail_grad_weight),
        "--active-grad-weight", str(args.active_grad_weight),
        "--laplacian-weight", str(args.laplacian_weight),
        "--high-conc-weight", str(args.high_conc_weight),
        "--edge-weight", str(args.edge_weight),
        "--range-weight", str(args.range_weight),
        "--active-threshold", str(args.active_threshold),
        "--high-threshold", str(args.high_threshold),
        "--best-metric", args.best_metric,
        "--early-stop-patience", str(args.early_stop_patience),
        "--early-stop-start-epoch", str(args.early_stop_start_epoch),
        "--quality-active-weight", str(args.quality_active_weight),
    ]


def prepare_diffusion_prior(args, files):
    if args.diffusion_checkpoint is not None:
        return require_file(args.diffusion_checkpoint)
    source = require_file(files[args.prior_ratio or args.ratios[0]])
    import torch
    from datasets.gas import GasDataset
    from train import check_selection_targets

    # Check every requested ratio before fitting the shared prior.
    for path in files.values():
        validation = GasDataset(
            which="validation", data_root=path, s=args.grid_size, training_samples=args.training_samples,
            return_sequence=True, seq_len=args.seq_len, window_stride=args.stride,
        )
        try:
            check_selection_targets(validation, args)
        finally:
            validation.reader.close()

    if not torch.cuda.is_available():
        raise RuntimeError("LIFT training requires a CUDA device. Use examples.synthetic_demo for CPU checks.")
    # Check backbone dependencies before fitting the prior.
    try:
        import_module("MambaNOModule_gas")
    except ImportError as exc:
        raise ImportError(f"Install the LIFT backbone dependencies before training: {exc}") from exc
    directory = args.outdir / "prior"
    checkpoint = directory / "best_diffusion_prior.pth"
    subprocess.run([
        sys.executable, "-u", "-m", "experiments.simulation.train_diffusion_prior",
        "--data-root", str(source), "--outdir", str(directory),
        "--grid-size", str(args.grid_size), "--training-samples", str(args.training_samples),
        "--batch-size", str(args.diffusion_batch_size), "--seq_len", str(args.seq_len),
        "--stride", str(args.stride), "--num-workers", str(args.num_workers),
        "--epochs", str(args.diffusion_epochs),
    ], check=True)
    return require_file(checkpoint)


def run_one(*, ratio_label, data_root, args):
    outdir = args.outdir / ratio_label
    name = "lift"
    command = build_base_cmd(args) + [
        "--data-root", str(require_file(data_root)), "--outdir", str(outdir),
        "--run-name", name, "--metrics-dir", str(outdir / "metrics"),
        "--checkpoint-dir", str(outdir / "checkpoints"),
    ]
    if args.resume:
        command.extend(["--resume", str(args.resume)])
    subprocess.run(command, check=True)
    checkpoint = require_file(outdir / "checkpoints" / f"best_{name}.pth")
    if args.num_viz_samples:
        figures = args.viz_outdir / ratio_label if args.viz_outdir else outdir / "figures"
        subprocess.run([
            sys.executable, "-m", "visualization.viz_lift",
            "--data-root", str(data_root), "--checkpoint", str(checkpoint),
            "--mambano-backbone", args.mambano_backbone,
            "--c-activation", args.c_activation, "--grid-size", str(args.grid_size),
            "--stride", str(args.stride),
            "--seq-len", str(args.seq_len), "--training-samples", str(args.training_samples),
            "--embed-dim", str(args.embed_dim), "--outdir", str(figures),
            "--num-samples", str(args.num_viz_samples), "--time-indices", args.viz_time_indices,
            "--num-workers", "0", *(["--show-sensors"] if args.show_sensors else []),
        ], check=True)
    return True


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(fromfile_prefix_chars="@")
    parser.convert_arg_line_to_args = shlex.split
    add_data_options(parser)
    parser.add_argument("--ratios", nargs="+", default=["1pct"])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--outdir", type=Path, default=Path("runs/simulation"))
    parser.add_argument("--resume", type=Path, help="Latest checkpoint of a single ratio")
    parser.add_argument("--viz-outdir", type=Path)
    parser.add_argument("--num-viz-samples", type=int, default=0)
    parser.add_argument("--viz-time-indices", default="0,2,4,7")
    parser.add_argument("--show-sensors", action="store_true")
    parser.add_argument("--mambano-backbone", type=str, default="modified", choices=["stable", "modified"])
    parser.add_argument("--grid-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--training-samples", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--embed-dim", type=int, default=32)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--pde-dx", type=float, default=1.5748)
    parser.add_argument("--pde-dy", type=float, default=1.5748)
    parser.add_argument("--pde-dt", type=float, default=1.0)
    parser.add_argument("--pde-diffusivity", type=float, default=0.1)
    parser.add_argument("--pde-weight", type=float, default=0.04)
    parser.add_argument("--pde-warmup", type=int, default=20)
    parser.add_argument("--diff-weight", type=float, default=0.02)
    parser.add_argument("--diff-start-epoch", type=int, default=20)
    parser.add_argument("--diff-warmup-epochs", type=int, default=10)
    parser.add_argument("--diffusion-checkpoint", type=Path, help="Load a pretrained denoiser from this checkpoint")
    parser.add_argument("--prior-ratio", help="Pretrain on this selected ratio (default: first)")
    parser.add_argument("--diffusion-epochs", type=int, default=120)
    parser.add_argument("--diffusion-batch-size", type=int, default=8)
    parser.add_argument("--src-loss-weight", type=float, default=0.05)
    parser.add_argument("--src-gauss-sigma", type=float, default=3.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--c-activation", type=str, default="identity", choices=["identity", "sigmoid", "softplus"])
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
    parser.add_argument("--best-metric", type=str, default="quality", choices=["quality", "rmse", "active_rmse", "high_rmse"])
    parser.add_argument("--quality-active-weight", type=float, default=0.5)
    parser.add_argument("--early-stop-patience", type=int, default=25)
    parser.add_argument("--early-stop-start-epoch", type=int, default=35)
    args = parser.parse_args(argv)
    if args.resume and (len(args.ratios) != 1 or not args.diffusion_checkpoint):
        parser.error("--resume needs one ratio and the corresponding --diffusion-checkpoint")
    if args.prior_ratio and args.prior_ratio not in args.ratios:
        parser.error("--prior-ratio must be among --ratios")
    if len(set(args.ratios)) != len(args.ratios) or any(
        not r or Path(r).name != r or r in {".", ".."} for r in args.ratios
    ):
        parser.error("Provide unique ratio labels without path components")
    if args.num_viz_samples < 0 or args.pde_weight <= 0 or args.diff_weight <= 0:
        parser.error("LIFT needs positive prior and PDE weights and nonnegative visualization count")
    return args


def main():
    args = parse_args()
    files = ratio_paths(args, args.ratios)
    args.diffusion_checkpoint = prepare_diffusion_prior(args, files)
    failures = []
    for index, (label, path) in enumerate(files.items(), 1):
        print(f"[{index}/{len(files)}] {label}: {path}", flush=True)
        try:
            if not run_one(ratio_label=label, data_root=path, args=args):
                failures.append(label)
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            print(f"{label}: {exc}", file=sys.stderr)
            failures.append(label)
    if failures:
        raise SystemExit(f"Failed ratios: {', '.join(failures)}")


if __name__ == "__main__":
    main()
