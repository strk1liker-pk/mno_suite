import argparse
import csv
import subprocess
import sys
from pathlib import Path

from datasets.real_responses import check_cached_run, input_digest, run_parameters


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
    return rows[0] if rows else {}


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
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, default=Path("runs_zhenshi/real_diffusion_wave/train_holdout"))
    parser.add_argument("--models", default="ours_lite,lstm,gru,transformer")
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
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--stop-on-fail", action="store_true")
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"输入文件不存在：{args.input}")

    digest = input_digest(args.input)
    models = parse_list(args.models)
    observed_counts = [int(x) for x in parse_list(args.observed_counts)]
    all_rows = []
    total = len(models) * len(observed_counts)
    current = 0

    for observed_count in observed_counts:
        for model in models:
            current += 1
            run_name = f"{model}_obs{observed_count}"
            run_dir = args.outdir / run_name
            done_file = run_dir / "DONE"
            failed_file = run_dir / "FAILED"
            summary_file = run_dir / f"summary_{model}_obs{observed_count}_seed{args.seed}.csv"

            print(f"\n===== [{current}/{total}] {run_name} =====", flush=True)
            if done_file.exists() and summary_file.exists() and not args.overwrite:
                row = read_summary(summary_file)
                check_cached_run(row, digest, dict(run_parameters(args), mask_seed=args.mask_seed))
                print(f"跳过已完成实验：{run_name}", flush=True)
                row["status"] = "skipped_done"
                all_rows.append(row)
                continue

            run_dir.mkdir(parents=True, exist_ok=True)
            if failed_file.exists():
                failed_file.unlink()
            cmd = [
                sys.executable,
                "experiments/real_sensors/train_real_sensor_holdout.py",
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

            (run_dir / "command.txt").write_text(" ".join(cmd), encoding="utf-8")
            code = stream_command(cmd, run_dir / "train_subprocess.log")
            if code == 0 and summary_file.exists():
                done_file.write_text("ok\n", encoding="utf-8")
                row = read_summary(summary_file)
                row["status"] = "done"
                all_rows.append(row)
            else:
                failed_file.write_text(f"exit_code={code}\n", encoding="utf-8")
                all_rows.append({
                    "model": model,
                    "observed_count": observed_count,
                    "seed": args.seed,
                    "status": "failed",
                    "exit_code": code,
                    "log_path": str(run_dir / "train_subprocess.log"),
                })
                print(f"实验失败：{run_name}，日志见 {run_dir / 'train_subprocess.log'}", flush=True)
                if args.stop_on_fail:
                    break
        if args.stop_on_fail and all_rows and all_rows[-1].get("status") == "failed":
            break

    write_all_summary(args.outdir / "all_summary.csv", all_rows)
    if any(row["status"] == "failed" for row in all_rows):
        raise RuntimeError("Incomplete comparison; check all_summary.csv")
    print(f"\n全部批量任务结束，汇总文件：{args.outdir / 'all_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
