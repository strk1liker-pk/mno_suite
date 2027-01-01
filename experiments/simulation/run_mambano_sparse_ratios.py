import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path


DATA_DIR = Path("data/avbp_sparse_ratios")
BASE_OUTDIR = Path("runs_avbp/mambano_sparse_v3")

RATIOS = [
    ("0p5pct", "0.5pct"),
    ("1pct", "1pct"),
    ("2pct", "2pct"),
    ("5pct", "5pct"),
    ("10pct", "10pct"),
    ("15pct", "15pct"),
    ("20pct", "20pct"),
]

BASE_CMD = [
    sys.executable, "-u", "train.py",
    "--algo", "mambano",
    "--grid-size", "128",
    "--epochs", "60",
    "--training-samples", "4048",
    "--batch-size", "16",
    "--seq_len", "8",
    "--stride", "1",
    "--num-workers", "8",
    "--embed-dim", "32",
    "--depth", "8",
    "--lr", "1e-4",
    "--weight-decay", "1e-5",
    "--warmup-epochs", "5",
    "--pde-dx", "1.5748",
    "--pde-dy", "1.5748",
    "--pde-dt", "1.0",
    "--pde-diffusivity", "0.1",
    "--pde-warmup", "35",
    "--diff-start-epoch", "40",
    "--diff-warmup-epochs", "10",
    "--src-loss-weight", "0.05",
    "--src-gauss-sigma", "3.0",
    "--grad-clip", "1.0",
    "--c-activation", "identity",
    "--loss-all-weight", "0.25",
    "--loss-active-weight", "0.70",
    "--loss-high-weight", "0.05",
    "--obs-consistency-weight", "0.05",
    "--tv-weight", "0.0",
    "--detail-grad-weight", "0.0",
    "--active-grad-weight", "0.005",
    "--laplacian-weight", "0.0",
    "--high-conc-weight", "0.0",
    "--edge-weight", "0.1",
    "--range-weight", "0.05",
    "--active-threshold", "0.005",
    "--high-threshold", "0.02",
    # 主观可视化 + 全场重建质量优先：用 RMSE 选最优权重（避免 active_rmse 把整体更好的轮次丢掉）
    "--best-metric", "rmse",
    "--early-stop-patience", "25",
    "--diff-weight", "0.00002",
    "--pde-weight", "0.000005",
]


def append_summary(summary_path: Path, line: str) -> None:
    with open(summary_path, "a", encoding="utf-8") as summary:
        summary.write(line + "\n")


def dataset_path(ratio_file_name: str) -> Path:
    return DATA_DIR / f"avbp_structured_dataset_128_sparse_{ratio_file_name}.h5"


def run_one(index: int, total: int, ratio_file_name: str, ratio_label: str, summary_path: Path) -> None:
    data_root = dataset_path(ratio_file_name)
    outdir = BASE_OUTDIR / ratio_label
    outdir.mkdir(parents=True, exist_ok=True)

    command_path = outdir / "train_command.txt"
    done_flag = outdir / "DONE"
    failed_flag = outdir / "FAILED"

    if done_flag.exists():
        print(f"[MambaNO] skip completed: {ratio_label}", flush=True)
        append_summary(summary_path, f"[SKIP] {ratio_label} already done")
        return

    if not data_root.exists():
        msg = f"dataset not found: {data_root}"
        failed_flag.write_text(msg + "\n", encoding="utf-8")
        append_summary(summary_path, f"[FAIL] {ratio_label} missing dataset")
        print(f"[MambaNO] {msg}. Continue next.", flush=True)
        return

    cmd = BASE_CMD + [
        "--data-root", str(data_root),
        "--outdir", str(outdir),
    ]

    print("\n" + "=" * 80, flush=True)
    print(f"[MambaNO] {index}/{total}: {ratio_label}", flush=True)
    print(f"[MambaNO] data: {data_root}", flush=True)
    print(f"[MambaNO] outdir: {outdir}", flush=True)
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
        append_summary(summary_path, f"[FAIL] {ratio_label} exception")
        print(f"[MambaNO] crashed before/while launching: {ratio_label}. Continue next.", flush=True)
        return

    if retcode == 0:
        done_flag.write_text(f"done at {datetime.now()}\nstarted at {started_at}\n", encoding="utf-8")
        append_summary(summary_path, f"[OK] {ratio_label}")
        print(f"[MambaNO] finished: {ratio_label}", flush=True)
        return

    failed_flag.write_text(
        f"failed at {datetime.now()}\nstarted at {started_at}\ncode={retcode}\n",
        encoding="utf-8",
    )
    append_summary(summary_path, f"[FAIL] {ratio_label} code={retcode}")
    print(f"[MambaNO] failed: {ratio_label}, code={retcode}. Continue next.", flush=True)


def main() -> None:
    BASE_OUTDIR.mkdir(parents=True, exist_ok=True)
    summary_path = BASE_OUTDIR / "summary.txt"
    append_summary(summary_path, f"\n===== started at {datetime.now()} =====")

    print(f"[MambaNO] total runs = {len(RATIOS)}", flush=True)
    for index, (ratio_file_name, ratio_label) in enumerate(RATIOS, start=1):
        run_one(index, len(RATIOS), ratio_file_name, ratio_label, summary_path)

    print(f"\n[MambaNO] all done. summary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
