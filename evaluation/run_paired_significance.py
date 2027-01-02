"""Evaluate a single-ratio comparison and analyze its paired test windows."""

import argparse
from pathlib import Path
import subprocess
import sys

from evaluation.evaluate_manifest import main as evaluate, read_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--reference", required=True, help="Reference model name in the manifest")
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--grid-size", type=int, default=128)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--metrics", nargs="+", default=["RMSE"])
    args = parser.parse_args()
    rows = read_manifest(args.manifest)
    names = [row["model"] for row in rows]
    if len({row["ratio"] for row in rows}) != 1 or args.reference not in names or len(names) < 2:
        parser.error("Supply a single ratio, one reference and at least one baseline")
    evaluations = args.outdir / "evaluations"
    evaluate(["--manifest", str(args.manifest), "--outdir", str(evaluations),
              "--data-root", args.data_root, "--batch-size", str(args.batch_size),
              "--seq-len", str(args.seq_len), "--stride", str(args.stride),
              "--grid-size", str(args.grid_size), "--device", args.device])
    folder = evaluations / rows[0]["ratio"]
    command = [sys.executable, "-m", "evaluation.analyze_paired_performance",
               "--reference", str(folder / args.reference), "--outdir", str(args.outdir),
               "--metrics", *args.metrics]
    for name in names:
        if name != args.reference:
            command += ["--baseline", f"{name}={folder / name}"]
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
