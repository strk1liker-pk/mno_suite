import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path


DATA_DIR = Path("data/avbp_sparse_ratios")
BASE_OUTDIR = Path("runs_avbp/baselines_v3")

RATIOS = [
    ("0p5pct", "0.5pct"),
    ("1pct", "1pct"),
    ("2pct", "2pct"),
]

MODELS = [
    {"name": "lmo", "algo": "lmo", "batch_size": 4},
    {"name": "pinn", "algo": "pinn", "batch_size": 16},
    {"name": "recfno", "algo": "recfno", "batch_size": 32},
    {"name": "lstm", "algo": "lstm", "batch_size": 64},
]

BASE_CMD = [
    sys.executable, "-u", "train.py",
    "--grid-size", "128",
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
    "--active-grad-weight", "0.0",
    "--laplacian-weight", "0.0",
    "--high-conc-weight", "0.0",
    "--edge-weight", "1.0",
    "--range-weight", "0.1",
    "--active-threshold", "0.005",
    "--high-threshold", "0.02",
    "--best-metric", "active_rmse",
    "--early-stop-patience", "20",
    "--diff-weight", "0.0",
    "--pde-weight", "0.0",
    "--no-diffusion-prior",
]


def append_summary(summary_path: Path, line: str) -> None:
    with open(summary_path, "a", encoding="utf-8") as summary:
        summary.write(line + "\n")


def dataset_path(ratio_file_name: str) -> Path:
    return DATA_DIR / f"avbp_structured_dataset_128_sparse_{ratio_file_name}.h5"


def run_one(
    run_index: int,
    total: int,
    ratio_file_name: str,
    ratio_label: str,
    model_info: dict,
    summary_path: Path,
) -> None:
    data_root = dataset_path(ratio_file_name)
    model_name = model_info["name"]
    algo = model_info["algo"]
    batch_size = str(model_info["batch_size"])

    outdir = BASE_OUTDIR / ratio_label / model_name
    outdir.mkdir(parents=True, exist_ok=True)

    command_path = outdir / "train_command.txt"
    done_flag = outdir / "DONE"
    failed_flag = outdir / "FAILED"

    run_name = f"{ratio_label}/{model_name}"
    if done_flag.exists():
        print(f"[Baseline] skip completed: {run_name}", flush=True)
        append_summary(summary_path, f"[SKIP] {run_name} already done")
        return

    if not data_root.exists():
        msg = f"dataset not found: {data_root}"
        failed_flag.write_text(msg + "\n", encoding="utf-8")
        append_summary(summary_path, f"[FAIL] {run_name} missing dataset")
        print(f"[Baseline] {msg}. Continue next.", flush=True)
        return

    cmd = BASE_CMD + [
        "--data-root", str(data_root),
        "--algo", algo,
        "--batch-size", batch_size,
        "--outdir", str(outdir),
    ]

    print("\n" + "=" * 80, flush=True)
    print(f"[Baseline] {run_index}/{total}: {run_name} | batch_size={batch_size}", flush=True)
    print(f"[Baseline] data: {data_root}", flush=True)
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
        failed_flag.write_text(f"failed at {datetime.now()}\n\n{error_text}", encoding="utf-8")
        append_summary(summary_path, f"[FAIL] {run_name} algo={algo} batch={batch_size} exception")
        print(f"[Baseline] crashed before/while launching: {run_name}. Continue next.", flush=True)
        return

    if retcode == 0:
        done_flag.write_text(f"done at {datetime.now()}\nstarted at {started_at}\n", encoding="utf-8")
        append_summary(summary_path, f"[OK] {run_name} algo={algo} batch={batch_size}")
        print(f"[Baseline] finished: {run_name}", flush=True)
        return

    failed_flag.write_text(
        f"failed at {datetime.now()}\nstarted at {started_at}\ncode={retcode}\n",
        encoding="utf-8",
    )
    append_summary(summary_path, f"[FAIL] {run_name} algo={algo} batch={batch_size} code={retcode}")
    print(f"[Baseline] failed: {run_name}, code={retcode}. Continue next.", flush=True)


def main() -> None:
    BASE_OUTDIR.mkdir(parents=True, exist_ok=True)
    summary_path = BASE_OUTDIR / "summary.txt"
    append_summary(summary_path, f"\n===== started at {datetime.now()} =====")

    total = len(RATIOS) * len(MODELS)
    print(f"[Baseline] total runs = {total}", flush=True)
    run_index = 0
    for ratio_file_name, ratio_label in RATIOS:
        for model_info in MODELS:
            run_index += 1
            run_one(run_index, total, ratio_file_name, ratio_label, model_info, summary_path)

    print(f"\n[Baseline] all done. summary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
