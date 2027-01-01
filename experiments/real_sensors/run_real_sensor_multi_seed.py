import argparse
import csv
import math
import subprocess
import sys
from pathlib import Path

from datasets.real_responses import check_cached_run, input_digest, run_parameters


def parse_ints(text):
    return [int(item.strip()) for item in text.split(",") if item.strip()]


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


def to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def mean(values):
    values = [v for v in values if math.isfinite(v)]
    return sum(values) / len(values) if values else float("nan")


def std(values):
    values = [v for v in values if math.isfinite(v)]
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1))


def parse_sensor_count(text):
    return len([item for item in str(text or "").split("|") if item.strip()])


def format_mean_std(mean_value, std_value):
    return f"{mean_value:.4f} ± {std_value:.4f}"


def validate_run_matrix(rows, observed_counts, seeds, mask_seeds):
    accepted_statuses = {"done", "skipped_done", "summary_only"}
    actual = {}
    for row in rows:
        if row.get("status") not in accepted_statuses:
            continue
        key = (
            int(row["observed_count"]),
            int(row["seed"]),
            int(row["mask_seed"]),
        )
        if key in actual:
            raise ValueError(
                "发现重复实验："
                f"observed_count={key[0]}, seed={key[1]}, mask_seed={key[2]}"
            )
        actual[key] = row

    if len({row.get("input_sha256") for row in actual.values()}) > 1:
        raise ValueError("Input files differ across runs")
    expected = {
        (observed_count, seed, mask_seed)
        for observed_count in observed_counts
        for seed in seeds
        for mask_seed in mask_seeds
    }
    missing = sorted(expected - set(actual))
    unexpected = sorted(set(actual) - expected)
    if missing or unexpected:
        messages = []
        if missing:
            messages.append(
                "缺失实验="
                + ", ".join(
                    f"obs{obs}/seed{seed}/mask{mask}"
                    for obs, seed, mask in missing
                )
            )
        if unexpected:
            messages.append(
                "计划外实验="
                + ", ".join(
                    f"obs{obs}/seed{seed}/mask{mask}"
                    for obs, seed, mask in unexpected
                )
            )
        raise RuntimeError("多 seed/mask 结果矩阵不完整：" + "；".join(messages))


def aggregate(rows, expected_runs_per_setting):
    out = []
    observed_counts = sorted({int(row["observed_count"]) for row in rows}, reverse=True)
    for obs in observed_counts:
        subset = [
            row
            for row in rows
            if int(row["observed_count"]) == obs
            and row.get("status") in {"done", "skipped_done", "summary_only"}
        ]
        if not subset:
            continue
        if len(subset) != expected_runs_per_setting:
            raise RuntimeError(
                f"observed_count={obs} 仅有 {len(subset)}/"
                f"{expected_runs_per_setting} 个完整结果。"
            )
        hidden_counts = {
            parse_sensor_count(row.get("hidden_sensors"))
            for row in subset
        }
        if len(hidden_counts) != 1:
            raise ValueError(
                f"observed_count={obs} 的被重建传感器数量不一致："
                f"{sorted(hidden_counts)}"
            )
        reconstructed_count = next(iter(hidden_counts))
        mae_values = [to_float(row.get("test_mae")) for row in subset]
        rmse_values = [to_float(row.get("test_rmse")) for row in subset]
        pearson_values = [to_float(row.get("test_pearson")) for row in subset]
        metric_values = {
            "test_mae": mae_values,
            "test_rmse": rmse_values,
            "test_pearson": pearson_values,
        }
        for metric_name, values in metric_values.items():
            invalid_indices = [
                index for index, value in enumerate(values)
                if not math.isfinite(value)
            ]
            if invalid_indices:
                raise ValueError(
                    f"observed_count={obs} 的 {metric_name} 包含无效值，"
                    f"实验序号={invalid_indices}"
                )
        mean_mae = mean(mae_values)
        std_mae = std(mae_values)
        mean_rmse = mean(rmse_values)
        std_rmse = std(rmse_values)
        mean_pearson = mean(pearson_values)
        std_pearson = std(pearson_values)
        item = {
            "observed_count": obs,
            "reconstructed_count": reconstructed_count,
            "runs": len(subset),
            "mean_mae": mean_mae,
            "std_mae": std_mae,
            "mean_rmse": mean_rmse,
            "std_rmse": std_rmse,
            "mean_pearson": mean_pearson,
            "std_pearson": std_pearson,
            "mae_mean_std": format_mean_std(mean_mae, std_mae),
            "rmse_mean_std": format_mean_std(mean_rmse, std_rmse),
            "pearson_mean_std": format_mean_std(mean_pearson, std_pearson),
            "std_ddof": 1,
            "aggregation_unit": "independent training run",
        }
        out.append(item)
    return out


def paper_rows(aggregate_rows, seeds, mask_seeds):
    seed_text = "|".join(str(seed) for seed in seeds)
    mask_seed_text = "|".join(str(seed) for seed in mask_seeds)
    return [
        {
            "observed_sensors": row["observed_count"],
            "reconstructed_sensors": row["reconstructed_count"],
            "runs": row["runs"],
            "MAE_mean_std": row["mae_mean_std"],
            "RMSE_mean_std": row["rmse_mean_std"],
            "Pearson_mean_std": row["pearson_mean_std"],
            "training_seeds": seed_text,
            "sensor_mask_seeds": mask_seed_text,
            "std_ddof": 1,
        }
        for row in aggregate_rows
    ]


def collect_existing_rows(args, observed_counts, seeds, mask_seeds):
    rows = []
    missing_files = []
    for observed_count in observed_counts:
        for seed in seeds:
            for mask_seed in mask_seeds:
                run_name = (
                    f"{args.model}_obs{observed_count}_"
                    f"seed{seed}_mask{mask_seed}"
                )
                run_dir = args.outdir / run_name
                summary_file = (
                    run_dir
                    / f"summary_{args.model}_obs{observed_count}_seed{seed}.csv"
                )
                if not summary_file.is_file():
                    missing_files.append(summary_file)
                    continue
                row = read_summary(summary_file)
                if not row.get("response_scale") or not row.get("input_sha256"):
                    raise ValueError(f"Missing training scale or input identity: {summary_file}")
                if int(row.get("observed_count", -1)) != observed_count:
                    raise ValueError(f"observed_count 与目录不一致：{summary_file}")
                if int(row.get("seed", -1)) != seed:
                    raise ValueError(f"seed 与目录不一致：{summary_file}")
                if int(row.get("mask_seed", -1)) != mask_seed:
                    raise ValueError(f"mask_seed 与目录不一致：{summary_file}")
                row["run_name"] = run_name
                row["status"] = "summary_only"
                rows.append(row)
    if missing_files:
        preview = "\n".join(str(path) for path in missing_files[:20])
        suffix = (
            f"\n……另有 {len(missing_files) - 20} 个缺失文件"
            if len(missing_files) > 20
            else ""
        )
        raise FileNotFoundError(
            "无法计算完整 mean ± std，以下实验结果缺失：\n"
            f"{preview}{suffix}"
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "outputs/real_diffusion_wave/diffusion_wave_processed_wide.csv"
        ),
    )
    parser.add_argument("--outdir", type=Path, default=Path("runs_zhenshi/real_diffusion_wave/train_holdout_multiseed"))
    parser.add_argument("--observed-counts", default="8,5,3")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--mask-seeds", default="0,1,2,3,4")
    parser.add_argument("--model", default="ours_lite_v2")
    parser.add_argument("--seq-len", type=int, default=96)
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--eval-stride", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--loss", default="huber", choices=["l1", "mse", "huber"])
    parser.add_argument("--delta-loss-weight", type=float, default=0.8)
    parser.add_argument("--device", default="")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--stop-on-fail", action="store_true")
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="不训练，只严格读取已有 seed/mask 测试结果并重新计算 mean ± std。",
    )
    args = parser.parse_args()

    if not args.summary_only and not args.input.exists():
        raise FileNotFoundError(f"输入文件不存在：{args.input}")

    digest = None if args.summary_only else input_digest(args.input)
    observed_counts = parse_ints(args.observed_counts)
    seeds = parse_ints(args.seeds)
    mask_seeds = parse_ints(args.mask_seeds)
    if not observed_counts or not seeds or not mask_seeds:
        raise ValueError("observed-counts、seeds 和 mask-seeds 均不能为空。")
    expected_runs_per_setting = len(seeds) * len(mask_seeds)

    if args.summary_only:
        all_rows = collect_existing_rows(
            args,
            observed_counts,
            seeds,
            mask_seeds,
        )
        validate_run_matrix(all_rows, observed_counts, seeds, mask_seeds)
        aggregate_rows = aggregate(all_rows, expected_runs_per_setting)
        write_csv(args.outdir / "multi_seed_summary.csv", all_rows)
        write_csv(
            args.outdir / "multi_seed_mean_std.csv",
            aggregate_rows,
        )
        write_csv(
            args.outdir / "paper_mean_std.csv",
            paper_rows(aggregate_rows, seeds, mask_seeds),
        )
        print(
            f"[Done] 已基于每种设置 {expected_runs_per_setting} 次独立训练"
            "重新计算 mean ± std。"
        )
        print(f"[Paper] {args.outdir / 'paper_mean_std.csv'}")
        return

    all_rows = []
    total = len(observed_counts) * len(seeds) * len(mask_seeds)
    idx = 0

    for obs in observed_counts:
        for seed in seeds:
            for mask_seed in mask_seeds:
                idx += 1
                run_name = f"{args.model}_obs{obs}_seed{seed}_mask{mask_seed}"
                run_dir = args.outdir / run_name
                summary_file = run_dir / f"summary_{args.model}_obs{obs}_seed{seed}.csv"
                done_file = run_dir / "DONE"
                failed_file = run_dir / "FAILED"
                print(f"\n===== [{idx}/{total}] {run_name} =====", flush=True)

                if done_file.exists() and summary_file.exists() and not args.overwrite:
                    row = read_summary(summary_file)
                    check_cached_run(row, digest, run_parameters(args))
                    row["run_name"] = run_name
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
                    "--model", args.model,
                    "--observed-count", str(obs),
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
                    "--seed", str(seed),
                    "--mask-seed", str(mask_seed),
                    "--num-workers", "0",
                ]
                if args.device:
                    cmd.extend(["--device", args.device])

                (run_dir / "command.txt").write_text(" ".join(cmd), encoding="utf-8")
                code = stream_command(cmd, run_dir / "train_subprocess.log")
                if code == 0 and summary_file.exists():
                    done_file.write_text("ok\n", encoding="utf-8")
                    row = read_summary(summary_file)
                    row["run_name"] = run_name
                    row["status"] = "done"
                    all_rows.append(row)
                else:
                    failed_file.write_text(f"exit_code={code}\n", encoding="utf-8")
                    all_rows.append({
                        "run_name": run_name,
                        "model": args.model,
                        "observed_count": obs,
                        "seed": seed,
                        "mask_seed": mask_seed,
                        "status": "failed",
                        "exit_code": code,
                        "log_path": str(run_dir / "train_subprocess.log"),
                    })
                    if args.stop_on_fail:
                        write_csv(args.outdir / "multi_seed_summary_partial.csv", all_rows)
                        raise RuntimeError(f"实验失败：{run_name}")

                write_csv(args.outdir / "multi_seed_summary_partial.csv", all_rows)

    validate_run_matrix(all_rows, observed_counts, seeds, mask_seeds)
    aggregate_rows = aggregate(all_rows, expected_runs_per_setting)
    write_csv(args.outdir / "multi_seed_summary.csv", all_rows)
    write_csv(args.outdir / "multi_seed_mean_std.csv", aggregate_rows)
    write_csv(
        args.outdir / "paper_mean_std.csv",
        paper_rows(aggregate_rows, seeds, mask_seeds),
    )
    print(f"\n多 seed/mask 实验完成：{args.outdir}")
    print(f"全部结果：{args.outdir / 'multi_seed_summary.csv'}")
    print(f"汇总结果：{args.outdir / 'multi_seed_mean_std.csv'}")
    print(f"论文表格：{args.outdir / 'paper_mean_std.csv'}")


if __name__ == "__main__":
    main()
