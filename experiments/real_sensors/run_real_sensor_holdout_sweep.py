import argparse
import itertools
import math
import sys
from pathlib import Path

from datasets.real_responses import fresh_output
from experiments.real_sensors.run_real_sensor_holdout_all import (
    read_summary, stream_command, validate_runs, write_all_summary as write_csv,
)


def parse_csv_values(text, cast=str):
    return [cast(item.strip()) for item in text.split(",") if item.strip()]


def score_row(row):
    if row.get("split") != "validation":
        raise ValueError("Expected a validation summary")
    score = float(row["val_rmse"])
    if not math.isfinite(score):
        raise ValueError("Nonfinite validation RMSE")
    return score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "--data-root", type=Path, required=True)
    parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, default=Path("runs/real_sensors/validation"))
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
    parser.add_argument("--stop-on-fail", action="store_true")
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Missing input: {args.input}")

    observed_counts = parse_csv_values(args.observed_counts, int)
    delta_weights = parse_csv_values(args.delta_loss_weights, float)
    lrs = parse_csv_values(args.lrs, float)
    hidden_dims = parse_csv_values(args.hidden_dims, int)
    seq_lens = parse_csv_values(args.seq_lens, int)
    losses = parse_csv_values(args.losses, str)

    validate_runs(args.layout, observed_counts, ["multiscale_bigru"])
    if not losses or set(losses) - {"huber", "mse", "l1"}:
        raise ValueError("Expected losses from huber, mse and l1")
    fresh_output(args.outdir)
    configs = list(itertools.product(observed_counts, delta_weights, lrs, hidden_dims, seq_lens, losses))
    if not configs or len(configs) != len(set(configs)):
        raise ValueError("Sweep must contain distinct, nonempty configurations")
    all_rows = []
    total = len(configs)

    for idx, (obs, delta, lr, hidden, seq_len, loss) in enumerate(configs, start=1):
        run_name = (
            f"val_obs{obs}_seed{args.seed}_mask{args.mask_seed}_delta{str(delta).replace('.', 'p')}"
            f"_lr{str(lr).replace('.', 'p')}_h{hidden}_t{seq_len}_{loss}"
        )
        run_dir = args.outdir / run_name
        summary_file = run_dir / f"validation_multiscale_bigru_obs{obs}_seed{args.seed}.csv"
        print(f"\n===== [{idx}/{total}] {run_name} =====", flush=True)
        log_path = args.outdir / "logs" / f"{run_name}.log"
        cmd = [
            sys.executable,
            "-m", "experiments.real_sensors.train_real_sensor_holdout",
            "--layout", str(args.layout),
            "--validation-only",
            "--input", str(args.input),
            "--outdir", str(run_dir),
            "--model", "multiscale_bigru",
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

        code = stream_command(cmd, log_path)
        if code == 0 and summary_file.exists():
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
            all_rows.append({
                "sweep_run": run_name,
                "model": "multiscale_bigru",
                "observed_count": obs,
                "delta_loss_weight": delta,
                "lr": lr,
                "hidden_dim": hidden,
                "seq_len_sweep": seq_len,
                "loss": loss,
                "status": "failed",
                "exit_code": code,
                "log_path": str(log_path),
            })
            if args.stop_on_fail:
                break

        write_csv(args.outdir / "sweep_summary_partial.csv", all_rows)

    finished = [row for row in all_rows if row.get("status") == "done"]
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
    print(f"Validation summary: {args.outdir / 'sweep_summary.csv'}")


if __name__ == "__main__":
    main()
