import argparse
import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path


DIFFUSION_SCRIPT = "experiments/simulation/train_diffusion_prior_avbp.py"
MAMBANO_SCRIPT = "experiments/simulation/run_mambano_sparse_ratios_smooth.py"
DEFAULT_DIFFUSION_DIR = Path("diffusion_checkpoints_smooth_sigma1p0")
DEFAULT_PIPELINE_OUTDIR = Path("runs_avbp/pipeline_smooth_stable_tuned_v1")
DEFAULT_MAMBANO_OUTDIR = Path("runs_avbp/mambano_sparse_smooth_sigma1p0_stable_tuned_v1")
DEFAULT_VIZ_OUTDIR = Path("viz_mambano_avbp/smooth_sigma1p0_sparse_stable_tuned_v1")


def append_log(log_path: Path, text: str) -> None:
    with open(log_path, "a", encoding="utf-8") as stream:
        stream.write(text.rstrip() + "\n")


def run_command(name: str, command: list[str], log_path: Path) -> int:
    command_text = " ".join(command)
    append_log(log_path, f"\n===== {name} started at {datetime.now()} =====")
    append_log(log_path, command_text)
    print("\n" + "=" * 80, flush=True)
    print(f"[Pipeline] Start: {name}", flush=True)
    print(command_text, flush=True)
    print("=" * 80, flush=True)
    try:
        retcode = subprocess.call(command)
    except KeyboardInterrupt:
        append_log(log_path, f"[INTERRUPTED] {name} at {datetime.now()}")
        raise
    except Exception:
        append_log(log_path, f"[EXCEPTION] {name} at {datetime.now()}\n{traceback.format_exc()}")
        return 1
    append_log(log_path, f"[DONE] {name} retcode={retcode} at {datetime.now()}")
    return retcode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline-outdir", type=Path, default=DEFAULT_PIPELINE_OUTDIR)
    parser.add_argument("--diffusion-outdir", type=Path, default=DEFAULT_DIFFUSION_DIR)
    parser.add_argument("--mambano-outdir", type=Path, default=DEFAULT_MAMBANO_OUTDIR)
    parser.add_argument("--viz-outdir", type=Path, default=DEFAULT_VIZ_OUTDIR)
    parser.add_argument("--diffusion-epochs", type=int, default=200)
    parser.add_argument("--reuse-diffusion-checkpoint", action="store_true")
    parser.add_argument("--ratios", nargs="+", default=["0.5pct", "1pct", "2pct", "5pct", "10pct", "15pct", "20pct"])
    parser.add_argument("--num-viz-samples", type=int, default=10)
    args = parser.parse_args()

    args.pipeline_outdir.mkdir(parents=True, exist_ok=True)
    log_path = args.pipeline_outdir / "pipeline.log"
    diffusion_checkpoint = args.diffusion_outdir / "best_diffusion_prior.pth"
    append_log(log_path, f"\n========== pipeline started at {datetime.now()} ==========")

    if not args.reuse_diffusion_checkpoint or not diffusion_checkpoint.exists():
        diffusion_command = [
            sys.executable, "-u", DIFFUSION_SCRIPT,
            "--outdir", str(args.diffusion_outdir),
            "--epochs", str(args.diffusion_epochs),
        ]
        retcode = run_command("diffusion_prior_smooth", diffusion_command, log_path)
        if retcode != 0:
            raise SystemExit(retcode)
    if not diffusion_checkpoint.exists():
        raise FileNotFoundError(f"找不到 smooth 扩散权重: {diffusion_checkpoint}")

    mambano_command = [
        sys.executable, "-u", MAMBANO_SCRIPT,
        "--diffusion-checkpoint", str(diffusion_checkpoint),
        "--outdir", str(args.mambano_outdir),
        "--viz-outdir", str(args.viz_outdir),
        "--num-viz-samples", str(args.num_viz_samples),
        "--ratios", *args.ratios,
    ]
    retcode = run_command("mambano_smooth_calibrate_and_train", mambano_command, log_path)
    if retcode != 0:
        raise SystemExit(retcode)
    append_log(log_path, f"[ALL DONE] pipeline finished at {datetime.now()}")
    print(f"\n[Pipeline] all done. log: {log_path}", flush=True)


if __name__ == "__main__":
    main()
