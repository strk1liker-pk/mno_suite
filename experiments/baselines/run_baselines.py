import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path


DATA_ROOT = "data/avbp_structured_dataset_128_expanded.h5"
BASE_OUTDIR = Path("runs_avbp/baselines_1pct")

BASE_CMD = [
    sys.executable, "-u", "train.py",
    "--grid-size", "128",
    "--data-root", DATA_ROOT,
    "--epochs", "50",
    "--training-samples", "4048",
    "--seq_len", "8",
    "--stride", "1",
    "--num-workers", "8",
    "--embed-dim", "32",
    "--depth", "8",
    "--lr", "2e-4",
    "--weight-decay", "1e-5",
    "--warmup-epochs", "5",
    "--pde-dx", "1.5748",
    "--pde-dy", "1.5748",
    "--pde-dt", "1.0",
    "--pde-diffusivity", "0.1",
    "--pde-warmup", "20",
    "--diff-start-epoch", "25",
    "--diff-warmup-epochs", "10",
    "--src-loss-weight", "0.05",
    "--src-gauss-sigma", "3.0",
    "--grad-clip", "1.0",
    "--c-activation", "identity",
    "--tv-weight", "0.0",
    "--detail-grad-weight", "0.05",
    "--edge-weight", "1.0",
    "--range-weight", "0.1",
    "--early-stop-patience", "20",
    "--diff-weight", "0.0",
    "--pde-weight", "0.0",
    "--no-diffusion-prior",
]

RUNS = [
    {"name": "lmo", "algo": "lmo", "batch_size": 4},
    {"name": "pinn", "algo": "pinn", "batch_size": 16},
    {"name": "recfno", "algo": "recfno", "batch_size": 32},
    {"name": "lstm", "algo": "lstm", "batch_size": 64},
]


def append_summary(summary_path: Path, line: str) -> None:
    with open(summary_path, "a", encoding="utf-8") as summary:
        summary.write(line + "\n")


def run_one(index: int, total: int, run: dict, summary_path: Path) -> None:
    name = run["name"]
    algo = run["algo"]
    batch_size = str(run["batch_size"])

    outdir = BASE_OUTDIR / name
    outdir.mkdir(parents=True, exist_ok=True)

    command_path = outdir / "train_command.txt"
    done_flag = outdir / "DONE"
    failed_flag = outdir / "FAILED"

    if done_flag.exists():
        print(f"[Baseline] skip completed: {name}", flush=True)
        append_summary(summary_path, f"[SKIP] {name} already done")
        return

    cmd = BASE_CMD + [
        "--algo", algo,
        "--batch-size", batch_size,
        "--outdir", str(outdir),
    ]

    print("\n" + "=" * 80, flush=True)
    print(f"[Baseline] {index}/{total}: {name} | batch_size={batch_size}", flush=True)
    print(f"[Baseline] outdir: {outdir}", flush=True)
    print(" ".join(cmd), flush=True)
    print("=" * 80, flush=True)

    failed_flag.unlink(missing_ok=True)
    command_path.write_text(" ".join(cmd) + "\n", encoding="utf-8")

    started_at = datetime.now()
    try:
        retcode = subprocess.call(cmd)
    except KeyboardInterrupt:
        raise
    except Exception:
        error_text = traceback.format_exc()
        failed_flag.write_text(
            f"failed at {datetime.now()}\n\n{error_text}",
            encoding="utf-8",
        )
        append_summary(summary_path, f"[FAIL] {name} algo={algo} batch={batch_size} exception")
        print(f"[Baseline] crashed before/while launching: {name}. Continue next.", flush=True)
        return

    if retcode == 0:
        done_flag.write_text(
            f"done at {datetime.now()}\nstarted at {started_at}\n",
            encoding="utf-8",
        )
        append_summary(summary_path, f"[OK] {name} algo={algo} batch={batch_size}")
        print(f"[Baseline] finished: {name}", flush=True)
        return

    failed_flag.write_text(
        f"failed at {datetime.now()}\nstarted at {started_at}\ncode={retcode}\n",
        encoding="utf-8",
    )
    append_summary(summary_path, f"[FAIL] {name} algo={algo} batch={batch_size} code={retcode}")
    print(f"[Baseline] failed: {name}, code={retcode}. Continue next.", flush=True)


def main() -> None:
    BASE_OUTDIR.mkdir(parents=True, exist_ok=True)
    summary_path = BASE_OUTDIR / "summary.txt"
    append_summary(summary_path, f"\n===== started at {datetime.now()} =====")

    print(f"[Baseline] total runs = {len(RUNS)}", flush=True)
    for index, run in enumerate(RUNS, start=1):
        run_one(index, len(RUNS), run, summary_path)

    print(f"\n[Baseline] all done. summary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
