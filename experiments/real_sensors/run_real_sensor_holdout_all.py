import argparse
import csv
import subprocess
import sys
from pathlib import Path

from datasets.real_responses import fresh_output, load_layout


TEMPORAL_MODELS = {"conv_gru", "multiscale_bigru", "lstm", "gru", "transformer", "resnet", "lmo", "recfno"}


def validate_runs(layout, counts, models):
    size = len(load_layout(layout)["sensors"])
    if not counts or len(set(counts)) != len(counts) or any(not 0 < n < size for n in counts):
        raise ValueError(f"Provide distinct observed counts in [1, {size - 1}]")
    if not models or len(set(models)) != len(models) or set(models) - TEMPORAL_MODELS:
        raise ValueError(f"Expected distinct models from {sorted(TEMPORAL_MODELS)}")


def parse_list(text):
    return [item.strip() for item in text.split(",") if item.strip()]


def stream_command(cmd, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log_file.write(line)
            log_file.flush()
        return process.wait()


def read_summary(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 1:
        raise ValueError(f"Expected a single summary row: {path}")
    return rows[0]


def write_all_summary(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "--data-root", type=Path, required=True)
    parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, default=Path("runs/real_sensors/temporal_comparison"))
    parser.add_argument("--models", default="conv_gru,lstm,gru,transformer")
    parser.add_argument("--observed-counts", default="8,5,3")
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--eval-stride", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--loss", default="huber", choices=["l1", "mse", "huber"])
    parser.add_argument("--delta-loss-weight", type=float, default=0.2)
    parser.add_argument("--device", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mask-seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--stop-on-fail", action="store_true")
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Missing input: {args.input}")

    models = parse_list(args.models)
    observed_counts = [int(x) for x in parse_list(args.observed_counts)]
    validate_runs(args.layout, observed_counts, models)
    fresh_output(args.outdir)
    all_rows = []
    total = len(models) * len(observed_counts)
    current = 0

    for observed_count in observed_counts:
        for model in models:
            current += 1
            run_name = f"{model}_obs{observed_count}"
            run_dir = args.outdir / run_name
            summary_file = run_dir / f"summary_{model}_obs{observed_count}_seed{args.seed}.csv"

            print(f"\n===== [{current}/{total}] {run_name} =====", flush=True)
            log_path = args.outdir / "logs" / f"{run_name}.log"
            cmd = [
                sys.executable,
                "-m", "experiments.real_sensors.train_real_sensor_holdout",
                "--layout", str(args.layout),
                "--input", str(args.input),
                "--outdir", str(run_dir),
                "--model", model,
                "--observed-count", str(observed_count),
                "--seq-len", str(args.seq_len),
                "--stride", str(args.stride),
                "--eval-stride", str(args.eval_stride),
                "--epochs", str(args.epochs),
                "--batch-size", str(args.batch_size),
                "--hidden-dim", str(args.hidden_dim),
                "--num-layers", str(args.num_layers),
                "--dropout", str(args.dropout),
                "--lr", str(args.lr),
                "--weight-decay", str(args.weight_decay),
                "--loss", args.loss,
                "--delta-loss-weight", str(args.delta_loss_weight),
                "--seed", str(args.seed),
                "--mask-seed", str(args.mask_seed),
                "--num-workers", str(args.num_workers),
            ]
            if args.device:
                cmd.extend(["--device", args.device])

            code = stream_command(cmd, log_path)
            if code == 0 and summary_file.exists():
                row = read_summary(summary_file)
                row["status"] = "done"
                all_rows.append(row)
            else:
                all_rows.append({
                    "model": model,
                    "observed_count": observed_count,
                    "seed": args.seed,
                    "status": "failed",
                    "exit_code": code,
                    "log_path": str(log_path),
                })
                print(f"Failed: {run_name}, see {log_path}", flush=True)
                if args.stop_on_fail:
                    break
        if args.stop_on_fail and all_rows and all_rows[-1].get("status") == "failed":
            break

    write_all_summary(args.outdir / "all_summary.csv", all_rows)
    if any(row["status"] == "failed" for row in all_rows):
        raise RuntimeError("Incomplete comparison; check all_summary.csv")
    print(f"Summary: {args.outdir / 'all_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
