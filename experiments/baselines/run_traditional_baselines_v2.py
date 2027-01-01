from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


DATA_DIR = Path("data")
OUTDIR = Path("runs_avbp/extended_baselines_v2")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument("--max-samples", type=int, default=0)
    args = parser.parse_args()

    cmd = [
        sys.executable,
        "-u",
        "experiments/baselines/run_extended_baselines_sparse_smooth.py",
        "--ratios",
        "0.5pct",
        "1pct",
        "2pct",
        "--data-dir",
        str(DATA_DIR),
        "--outdir",
        str(OUTDIR),
        "--no-run-trainable",
        "--run-traditional",
        "--traditional-num-workers",
        "0",
        "--traditional-max-samples",
        str(args.max_samples),
        "--traditional-progress-every",
        str(args.progress_every),
    ]
    print("[RUN]", " ".join(cmd))
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
