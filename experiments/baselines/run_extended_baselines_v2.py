from __future__ import annotations

import subprocess
import sys
from pathlib import Path


OUTDIR = Path("runs_avbp/extended_baselines_v2")


def main() -> None:
    cmd = [
        sys.executable,
        "-u",
        "experiments/baselines/run_extended_baselines_sparse_smooth.py",
        "--ratios",
        "0.5pct",
        "1pct",
        "2pct",
        "--epochs",
        "60",
        "--grad-accum-steps",
        "2",
        "--num-workers",
        "0",
        "--traditional-num-workers",
        "0",
        "--outdir",
        str(OUTDIR),
    ]
    print("[RUN]", " ".join(cmd))
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
