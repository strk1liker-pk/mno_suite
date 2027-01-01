"""Evaluate LIFT and three baselines, then run paired significance tests."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from evaluation.receipts import matches_evaluation

ROOT = Path(__file__).resolve().parents[1]


def show_and_run(command: list[str], dry_run: bool) -> None:
    print("[RUN]", " ".join(command), flush=True)
    if not dry_run:
        subprocess.run(command, cwd=ROOT, check=True)


def evaluations_complete(eval_dir: Path, args: argparse.Namespace) -> bool:
    from evaluation.run_paper_mean_std_all import resolve_core_baseline_checkpoint

    data = args.data_dir / "avbp_structured_dataset_128_sparse_1pct.h5"
    checkpoints = {
        "ours": args.lift_checkpoint,
        "resnet": args.extended_root / "trainable/1pct/resnet/checkpoints/best_resnet_1pct.pth",
    }
    for model in ("lmo", "recfno"):
        checkpoints[model] = resolve_core_baseline_checkpoint(args, "1pct", model, model)
    return all(
        matches_evaluation(eval_dir / "1pct" / model / "summary_mean_std.csv", data, checkpoint,
                           model=model, split="test", ratio="1pct", seq_len=8, stride=1, load_mode="strict")
        for model, checkpoint in checkpoints.items()
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("runs_avbp/paired_significance_1pct"),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(
            "data"
        ),
    )
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=Path("checkpoints"),
    )
    parser.add_argument(
        "--extended-root",
        type=Path,
        default=Path("runs_avbp/extended_baselines_v2"),
    )
    parser.add_argument(
        "--lift-checkpoint",
        type=Path,
        default=Path("runs/lift/1pct/checkpoints/best_mambano_smooth_modified_1pct.pth"),
    )
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--min-eval-batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument(
        "--reuse-evaluations",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse complete per-sample CSV files in outdir/evaluations.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--core-root", type=Path, default=Path("runs_avbp/baselines_smooth_sigma1p0_v1"))
    args = parser.parse_args()
    args.use_final_viz_core_1pct = False

    eval_dir = args.outdir / "evaluations"
    stats_dir = args.outdir / "statistics"

    evaluation_command = [
        sys.executable,
        "-u",
        str(ROOT / "evaluation/run_paper_mean_std_all.py"),
        "--outdir", str(eval_dir),
        "--data-dir", str(args.data_dir),
        "--checkpoint-root", str(args.checkpoint_root),
        "--core-root", str(args.core_root), "--no-use-final-viz-core-1pct",
        "--extended-root", str(args.extended_root),
        "--run-ours",
        "--ours-ratios", "1pct",
        "--use-final-viz-1pct",
        "--final-viz-ours-ckpt", str(args.lift_checkpoint),
        "--run-trainable",
        "--trainable-ratios", "1pct",
        "--trainable-models", "resnet",
        "--run-core-1pct",
        "--core-ratios", "1pct",
        "--core-models", "lmo", "recfno",
        "--no-run-traditional",
        "--no-run-manifest",
        "--no-skip-missing",
        "--split", "test",
        "--training-samples", "4048",
        "--seq-len", "8",
        "--stride", "1",
        "--eval-batch-size", str(args.eval_batch_size),
        "--no-use-model-batch-size",
        "--min-eval-batch-size", str(args.min_eval_batch_size),
        "--num-workers", str(args.num_workers),
        "--progress-every", str(args.progress_every),
    ]
    if args.reuse_evaluations and evaluations_complete(eval_dir, args):
        print(f"[Reuse] complete evaluations found: {eval_dir}", flush=True)
    else:
        show_and_run(evaluation_command, args.dry_run)

    analysis_command = [
        sys.executable,
        "-u",
        str(ROOT / "evaluation/analyze_paired_performance.py"),
        "--reference", str(eval_dir / "1pct" / "ours"),
        "--baseline", f"ResNet={eval_dir / '1pct' / 'resnet'}",
        "--baseline", f"LMO={eval_dir / '1pct' / 'lmo'}",
        "--baseline", f"RecFNO={eval_dir / '1pct' / 'recfno'}",
        "--metrics", "RMSE",
        "--outdir", str(stats_dir),
    ]
    show_and_run(analysis_command, args.dry_run)

    if not args.dry_run:
        print(f"[Done] {stats_dir / 'paired_significance.csv'}", flush=True)
        print(f"[Done] {stats_dir / 'paired_significance.md'}", flush=True)


if __name__ == "__main__":
    main()
