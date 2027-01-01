import argparse
import csv
import itertools
import math
import subprocess
import sys
from pathlib import Path

from datasets.real_responses import check_cached_run, input_digest, run_parameters


def parse_csv_values(text, cast=str):
    return [cast(item.strip()) for item in text.split(",") if item.strip()]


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


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def score_row(row):
    if row.get("split") != "validation":
        raise ValueError("Expected a validation summary")
    score = float(row["val_rmse"])
    if not math.isfinite(score):
        raise ValueError("Nonfinite validation RMSE")
    return score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, default=Path("runs_zhenshi/real_diffusion_wave/sweep_ours_v2"))
    parser.add_argument("--observed-counts", default="8,5,3")
    parser.add_argument("--delta-loss-weights", default="0,0.1,0.2,0.5,0.8,1.0")
    parser.add_argument("--lrs", default="0.001,0.0005")
    parser.add_argument("--hidden-dims", default="128")
    parser.add_argument("--seq-lens", default="128")
    parser.add_argument("--losses", default="huber")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--eval-stride", type=int, default=32)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mask-seed", type=int, default=0)
    parser.add_argument("--device", default="")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--stop-on-fail", action="store_true")
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"输入文件不存在：{args.input}")

    observed_counts = parse_csv_values(args.observed_counts, int)
    delta_weights = parse_csv_values(args.delta_loss_weights, float)
    lrs = parse_csv_values(args.lrs, float)
    hidden_dims = parse_csv_values(args.hidden_dims, int)
    seq_lens = parse_csv_values(args.seq_lens, int)
    losses = parse_csv_values(args.losses, str)

    digest = input_digest(args.input)
    configs = list(itertools.product(observed_counts, delta_weights, lrs, hidden_dims, seq_lens, losses))
    all_rows = []
    total = len(configs)

    for idx, (obs, delta, lr, hidden, seq_len, loss) in enumerate(configs, start=1):
        run_name = (
            f"val_obs{obs}_seed{args.seed}_mask{args.mask_seed}_delta{str(delta).replace('.', 'p')}"
            f"_lr{str(lr).replace('.', 'p')}_h{hidden}_t{seq_len}_{loss}"
        )
        run_dir = args.outdir / run_name
        summary_file = run_dir / f"validation_ours_lite_v2_obs{obs}_seed{args.seed}.csv"
        done_file = run_dir / "DONE"
        failed_file = run_dir / "FAILED"

        print(f"\n===== [{idx}/{total}] {run_name} =====", flush=True)
        if done_file.exists() and summary_file.exists() and not args.overwrite:
            row = read_summary(summary_file)
            check_cached_run(row, digest, run_parameters(args, seq_len=seq_len, hidden_dim=hidden,
                                                        lr=lr, loss=loss, delta_loss_weight=delta))
            row.update({
                "sweep_run": run_name,
                "delta_loss_weight": delta,
                "lr": lr,
                "hidden_dim": hidden,
                "seq_len_sweep": seq_len,
                "loss": loss,
                "status": "skipped_done",
            })
            all_rows.append(row)
            print("跳过已完成。", flush=True)
            continue

        run_dir.mkdir(parents=True, exist_ok=True)
        if failed_file.exists():
            failed_file.unlink()

        cmd = [
            sys.executable,
            "experiments/real_sensors/train_real_sensor_holdout.py",
            "--validation-only",
            "--input", str(args.input),
            "--outdir", str(run_dir),
            "--model", "ours_lite_v2",
            "--observed-count", str(obs),
            "--seq-len", str(seq_len),
            "--stride", str(args.stride),
            "--eval-stride", str(args.eval_stride),
            "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
            "--hidden-dim", str(hidden),
            "--num-layers", str(args.num_layers),
            "--dropout", str(args.dropout),
            "--lr", str(lr),
            "--weight-decay", str(args.weight_decay),
            "--loss", loss,
            "--delta-loss-weight", str(delta),
            "--seed", str(args.seed),
            "--mask-seed", str(args.mask_seed),
        ]
        if args.device:
            cmd.extend(["--device", args.device])

        (run_dir / "command.txt").write_text(" ".join(cmd), encoding="utf-8")
        code = stream_command(cmd, run_dir / "train_subprocess.log")
        if code == 0 and summary_file.exists():
            done_file.write_text("ok\n", encoding="utf-8")
            row = read_summary(summary_file)
            row.update({
                "sweep_run": run_name,
                "delta_loss_weight": delta,
                "lr": lr,
                "hidden_dim": hidden,
                "seq_len_sweep": seq_len,
                "loss": loss,
                "status": "done",
            })
            all_rows.append(row)
        else:
            failed_file.write_text(f"exit_code={code}\n", encoding="utf-8")
            all_rows.append({
                "sweep_run": run_name,
                "model": "ours_lite_v2",
                "observed_count": obs,
                "delta_loss_weight": delta,
                "lr": lr,
                "hidden_dim": hidden,
                "seq_len_sweep": seq_len,
                "loss": loss,
                "status": "failed",
                "exit_code": code,
                "log_path": str(run_dir / "train_subprocess.log"),
            })
            if args.stop_on_fail:
                break

        write_csv(args.outdir / "sweep_summary_partial.csv", all_rows)

    finished = [row for row in all_rows if row.get("status") in {"done", "skipped_done"}]
    for row in finished:
        row["selection_score"] = score_row(row)
    best = []
    for obs in sorted({int(row["observed_count"]) for row in finished}, reverse=True):
        subset = [row for row in finished if int(row["observed_count"]) == obs]
        if subset:
            best.append(min(subset, key=lambda row: float(row["selection_score"])))

    write_csv(args.outdir / "sweep_summary.csv", all_rows)
    if not best or len(finished) != total:
        raise RuntimeError("Incomplete validation sweep; check sweep_summary.csv")
    write_csv(args.outdir / "sweep_best_by_observed_count.csv", best)
    print(f"\n扫参结束：{args.outdir}")
    print(f"汇总：{args.outdir / 'sweep_summary.csv'}")
    print(f"最佳：{args.outdir / 'sweep_best_by_observed_count.csv'}")


if __name__ == "__main__":
    main()
