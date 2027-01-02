from __future__ import annotations

import argparse
import csv
import math
import statistics
import subprocess
import sys
import json

from pathlib import Path

from datasets.real_responses import fresh_output, input_digest, load_layout

DEFAULT_BATCH_SIZES = {"lift": 16, "lmo": 8, "recfno": 16, "resnet": 32}
DEFAULT_LEARNING_RATES = {"lift": 2.0e-4, "lmo": 5.0e-4, "recfno": 1.0e-3, "resnet": 1.0e-3}


def parse_list(text: str, cast=str) -> list:
    return [cast(item.strip()) for item in text.split(",") if item.strip()]


def parse_overrides(text: str) -> dict[str, int]:
    values = dict(DEFAULT_BATCH_SIZES)
    for item in parse_list(text):
        name, raw = item.split("=", 1)
        values[name.strip()] = int(raw)
    return values


def parse_float_overrides(text: str) -> dict[str, float]:
    values = dict(DEFAULT_LEARNING_RATES)
    for item in parse_list(text):
        name, raw = item.split("=", 1)
        values[name.strip()] = float(raw)
    return values


def verify_request(previous, current, allow_code_update=False):
    if previous == current:
        return False
    old_config = {k: v for k, v in previous.items() if k != 'code_sha256'}
    new_config = {k: v for k, v in current.items() if k != 'code_sha256'}
    if allow_code_update and old_config == new_config:
        return True
    raise ValueError("Run identity changed; choose a new output directory.")


def stream_command(command: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write('[Command args] ' + json.dumps(command, ensure_ascii=False) + '\n')
        log.flush()
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        return process.wait()


def read_one(path: Path) -> dict:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1:
        raise ValueError(f"Expected one row, got {len(rows)}: {path}")
    return rows[0]


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def mean_std(values: list[float]) -> tuple[float, float]:
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError('Cannot aggregate absent or nonfinite metrics.')
    return statistics.fmean(values), statistics.stdev(values) if len(values) > 1 else float('nan')


def aggregate(rows: list[dict], models: list[str], observed_counts: list[int],
              expected_runs: int) -> list[dict]:
    output = []
    for model in models:
        for observed_count in observed_counts:
            subset = [
                row for row in rows
                if row.get("status") == "done"
                and row["model"] == model
                and int(row["observed_count"]) == observed_count
            ]
            if len(subset) != expected_runs:
                raise RuntimeError(
                    f"Incomplete results: {model}/obs{observed_count}="
                    f"{len(subset)}/{expected_runs}"
                )
            if len({(r['seed'], r['mask_seed']) for r in subset}) != expected_runs:
                raise ValueError('Duplicate seed and mask pair.')
            counts = {int(row["reconstructed_count"]) for row in subset}
            if len(counts) != 1 or min(counts) < 1:
                raise ValueError("Inconsistent held-out sensor counts")
            item = {
                "model": model,
                "observed_sensors": observed_count,
                "reconstructed_sensors": counts.pop(),
                "runs": len(subset),
                "aggregation_unit": "independent training run",
                "std_ddof": 1 if expected_runs > 1 else '',
                "statistics": 'single_run' if expected_runs == 1 else 'across_runs',
            }
            for metric in ("mae", "rmse", "pearson"):
                values = [float(row[f"test_{metric}"]) for row in subset]
                mean, std = mean_std(values)
                item[f"{metric}_mean"] = mean
                item[f"{metric}_std"] = std if len(subset) > 1 else ''
                item[f"{metric}_mean_std"] = f"{mean:.4f} ± {std:.4f}" if len(subset) > 1 else f'{mean:.4f}'
            output.append(item)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare field models on held-out sensor responses."
    )
    parser.add_argument("--input", "--data-root", type=Path, required=True)
    parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--models", default="lift,lmo,recfno,resnet")
    parser.add_argument("--observed-counts", default="8,5,3")
    parser.add_argument("--seeds", default="42")
    parser.add_argument("--mask-seeds", default="0")
    parser.add_argument("--grid-size", type=int, default=128)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--eval-stride", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size-overrides", default="")
    parser.add_argument("--embed-dim", type=int, default=32)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--modes", type=int, default=16)
    parser.add_argument("--lr-overrides", default="")
    parser.add_argument("--weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--loss", choices=["huber", "l1", "mse"], default="huber")
    parser.add_argument("--delta-loss-weight", type=float, default=0.8)
    parser.add_argument("--observed-loss-weight", type=float, default=0.05)
    parser.add_argument("--early-stop-start-epoch", type=int, default=20)
    parser.add_argument("--early-stop-patience", type=int, default=15)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--lift-init-checkpoint", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-on-fail", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--input-fill', choices=['sparse', 'idw'], default='idw')
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument('--progress-every', type=int, default=25)
    args = parser.parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(f"Missing CSV: {args.input}")
    models = parse_list(args.models)
    unsupported = sorted(set(models) - {"lift", "lmo", "recfno", "resnet"})
    if unsupported:
        raise ValueError(f"Unsupported models: {unsupported}")
    observed_counts = parse_list(args.observed_counts, int)
    seeds = parse_list(args.seeds, int)
    mask_seeds = parse_list(args.mask_seeds, int)
    for values in (models, observed_counts, seeds, mask_seeds):
        if not values or len(values) != len(set(values)):
            raise ValueError('Model, seed and setting lists must be nonempty and distinct.')
    sensor_count = len(load_layout(args.layout)["sensors"])
    if any(not 0 < n < sensor_count for n in observed_counts):
        raise ValueError("Every setting must include observed and held-out sensors")
    batch_sizes = parse_overrides(args.batch_size_overrides)
    learning_rates = parse_float_overrides(args.lr_overrides)
    if set(batch_sizes) != set(DEFAULT_BATCH_SIZES) or set(learning_rates) != set(DEFAULT_LEARNING_RATES):
        raise ValueError("Unknown model in batch-size or learning-rate overrides")
    if min(batch_sizes.values()) < 1 or not all(math.isfinite(v) and v > 0 for v in learning_rates.values()):
        raise ValueError("Batch sizes and learning rates must be positive")
    identity = dict(
        command={k: str(v) for k, v in vars(args).items() if k not in {"resume", "progress_every", "stop_on_fail"}},
        input_sha256=input_digest(args.input), layout_sha256=input_digest(args.layout),
        code_sha256=input_digest(Path(__file__).with_name("train_real_sensor_field_holdout.py")),
        init_sha256=input_digest(args.lift_init_checkpoint) if args.lift_init_checkpoint else "",
    )
    request_path = args.outdir / "request.json"
    if args.resume:
        verify_request(json.loads(request_path.read_text(encoding="utf-8")), identity)
    else:
        fresh_output(args.outdir)
        with request_path.open("x", encoding="utf-8") as stream:
            json.dump(identity, stream, indent=2)
    total = len(models) * len(observed_counts) * len(seeds) * len(mask_seeds)
    rows = []
    task_index = 0

    for model in models:
        for observed_count in observed_counts:
            for seed in seeds:
                for mask_seed in mask_seeds:
                    task_index += 1
                    name = f"{model}_obs{observed_count}_seed{seed}_mask{mask_seed}"
                    run_dir = args.outdir / name
                    summary_path = run_dir / "summary.csv"
                    print(f"\n===== [{task_index}/{total}] {name} =====", flush=True)
                    command = [
                        sys.executable, "-u", "-m", "experiments.real_sensors.train_real_sensor_field_holdout",
                        "--input", str(args.input), "--layout", str(args.layout),
                        "--outdir", str(run_dir),
                        "--model", model,
                        "--observed-count", str(observed_count),
                        "--seed", str(seed),
                        "--mask-seed", str(mask_seed),
                        "--grid-size", str(args.grid_size),
                        "--seq-len", str(args.seq_len),
                        "--stride", str(args.stride),
                        "--eval-stride", str(args.eval_stride),
                        "--epochs", str(args.epochs),
                        "--batch-size", str(batch_sizes[model]),
                        "--embed-dim", str(args.embed_dim),
                        "--depth", str(args.depth),
                        "--modes", str(args.modes),
                        "--lr", str(learning_rates[model]),
                        "--weight-decay", str(args.weight_decay),
                        "--loss", args.loss,
                        "--delta-loss-weight", str(args.delta_loss_weight),
                        "--observed-loss-weight", str(args.observed_loss_weight),
                        "--early-stop-start-epoch", str(args.early_stop_start_epoch),
                        "--early-stop-patience", str(args.early_stop_patience),
                        "--num-workers", str(args.num_workers),
                        "--device", args.device,
                        "--amp" if args.amp else "--no-amp",
                        '--input-fill', args.input_fill,
                        '--progress-every', str(args.progress_every),
                    ]
                    if args.save_predictions:
                        command.append("--save-predictions")
                    if model == "lift" and args.lift_init_checkpoint is not None:
                        command.extend([
                            "--init-checkpoint", str(args.lift_init_checkpoint)
                        ])
                    if args.resume and (run_dir / "latest.pth").is_file():
                        command.append("--resume")
                    log_path = args.outdir / "logs" / f"{name}.log"
                    code = stream_command(command, log_path)
                    if code == 0 and summary_path.is_file():
                        row = read_one(summary_path)
                        if (row["input_sha256"] != identity["input_sha256"]
                                or row["layout_sha256"] != identity["layout_sha256"]
                                or not Path(row["checkpoint"]).is_file()):
                            raise ValueError(f"Inconsistent run summary: {name}")
                        row["status"] = "done"
                        rows.append(row)
                    else:
                        rows.append({
                            "model": model,
                            "observed_count": observed_count,
                            "seed": seed,
                            "mask_seed": mask_seed,
                            "status": "failed",
                            "exit_code": code,
                            "log": str(log_path),
                        })
                        write_csv(args.outdir / "all_summary.csv", rows)
                        if args.stop_on_fail:
                            raise RuntimeError(f"Run failed: {name}, see log {log_path}")
                    write_csv(args.outdir / 'all_summary.csv', rows)

    write_csv(args.outdir / "all_summary.csv", rows)
    paper_rows = aggregate(
        rows, models, observed_counts, len(seeds) * len(mask_seeds)
    )
    write_csv(args.outdir / "paper_mean_std.csv", paper_rows)
    print(f"\n[Done] raw={args.outdir / 'all_summary.csv'}", flush=True)
    print(f"[Done] summary={args.outdir / 'paper_mean_std.csv'}", flush=True)


if __name__ == "__main__":
    main()
