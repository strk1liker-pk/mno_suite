"""Evaluate checkpoints from a CSV manifest using a common reconstruction protocol."""

import argparse
import csv
from pathlib import Path
import subprocess
import sys

from datasets.paths import add_data_options, ratio_paths, require_file


def read_manifest(path):
    with require_file(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("The evaluation manifest has no rows")
    seen = set()
    for line, row in enumerate(rows, 2):
        if not all((row.get(k) or "").strip() for k in ("ratio", "model", "checkpoint")):
            raise ValueError(f"{path}:{line}: expected ratio, model and checkpoint")
        key = (row["ratio"], row["model"])
        if any(Path(x).name != x or x in {".", ".."} for x in key) or key in seen:
            raise ValueError(f"{path}:{line}: invalid or duplicate ratio/model: {key}")
        seen.add(key)
        row["checkpoint"] = path.parent / row["checkpoint"]
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="CSV: ratio,model,checkpoint[,preset,embed_dim,depth]. Paths relative to CSV.")
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    add_data_options(parser)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--grid-size", type=int, default=128)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    rows = read_manifest(args.manifest)
    files = ratio_paths(args, [r["ratio"] for r in rows])
    failures = []
    for row in rows:
        ratio, name = row["ratio"], row["model"]
        command = [
            sys.executable, "-m", "evaluation.eval_learned_sparse_mean_std",
            "--data-root", str(files[ratio]), "--ratio", ratio, "--model-name", name,
            "--preset", row.get("preset") or name, "--checkpoint", str(row["checkpoint"]),
            "--outdir", str(args.outdir / ratio / name), "--split", args.split,
            "--grid-size", str(args.grid_size), "--seq-len", str(args.seq_len),
            "--stride", str(args.stride), "--batch-size", str(args.batch_size),
            "--num-workers", str(args.num_workers), "--device", args.device,
        ]
        for key in ("embed_dim", "depth"):
            if row.get(key):
                command += ["--" + key.replace("_", "-"), row[key]]
        if args.dry_run:
            print(subprocess.list2cmdline(command))
            continue
        try:
            require_file(row["checkpoint"])
            require_file(files[ratio])
            subprocess.run(command, check=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            print(f"{ratio}/{name}: {exc}", file=sys.stderr)
            failures.append(f"{ratio}/{name}")
    if failures:
        raise SystemExit("Failed evaluations: " + ", ".join(failures))


if __name__ == "__main__":
    main()
