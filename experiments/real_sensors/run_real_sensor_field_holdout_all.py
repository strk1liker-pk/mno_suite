from __future__ import annotations

import argparse
import csv
import math
import statistics
import subprocess
import sys
import json
import hashlib
import time
from pathlib import Path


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


def starting_batch_size(requested: int, previous: dict) -> int:
    # 用户提高初始batch时重新尝试；同一请求续跑才复用已知的OOM上限。
    if previous.get('requested_batch_size') == requested:
        return max(1, min(requested, int(previous['batch_size'])))
    return requested


def verify_request(previous, current, allow_code_update=False):
    if previous == current:
        return False
    old_config = {k: v for k, v in previous.items() if k != 'code_sha256'}
    new_config = {k: v for k, v in current.items() if k != 'code_sha256'}
    if allow_code_update and old_config == new_config:
        return True
    raise ValueError('配置/数据或代码已变化；仅代码修复可显式使用 --allow-code-update，其他变化须使用新目录。')


def stream_command(command: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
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
        raise ValueError(f"预期一行摘要，实际为 {len(rows)}：{path}")
    return rows[0]


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"没有内容可写：{path}")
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
        raise ValueError('不能汇总空值、NaN或Inf。')
    return statistics.fmean(values), statistics.stdev(values) if len(values) > 1 else float('nan')


def aggregate(rows: list[dict], models: list[str], observed_counts: list[int],
              expected_runs: int) -> list[dict]:
    output = []
    for model in models:
        for observed_count in observed_counts:
            subset = [
                row for row in rows
                if row.get("status") in {"done", "skipped_done"}
                and row["model"] == model
                and int(row["observed_count"]) == observed_count
            ]
            if len(subset) != expected_runs:
                raise RuntimeError(
                    f"结果矩阵不完整：{model}/obs{observed_count}="
                    f"{len(subset)}/{expected_runs}"
                )
            if len({(r['seed'], r['mask_seed']) for r in subset}) != expected_runs:
                raise ValueError('重复seed/mask组合。')
            item = {
                "model": model,
                "observed_sensors": observed_count,
                "reconstructed_sensors": 9 - observed_count,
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
        description="批量运行真实扩散波二维场输出—传感器点读出实验。"
    )
    parser.add_argument("--input", type=Path, required=True)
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
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--stop-on-fail", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--input-fill', choices=['sparse', 'idw'], default='idw')
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument('--progress-every', type=int, default=25)
    parser.add_argument('--allow-code-update', action='store_true', help='显式接受代码修复续跑；仍严格匹配数据与全部实验参数，并保留原请求审计。')
    args = parser.parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(f"输入CSV不存在：{args.input}")
    models = parse_list(args.models)
    unsupported = sorted(set(models) - {"lift", "lmo", "recfno", "resnet"})
    if unsupported:
        raise ValueError(f"不支持的模型：{unsupported}")
    observed_counts = parse_list(args.observed_counts, int)
    seeds = parse_list(args.seeds, int)
    mask_seeds = parse_list(args.mask_seeds, int)
    for values in (models, observed_counts, seeds, mask_seeds):
        if not values or len(values) != len(set(values)):
            raise ValueError('模型/种子/设置列表不能为空或重复。')
    if not set(observed_counts) <= {8, 5, 3}:
        raise ValueError('observed-counts只支持8,5,3。')
    if args.overwrite:
        raise ValueError('为保留历史结果，请为重训使用新的outdir。')
    batch_sizes = parse_overrides(args.batch_size_overrides)
    learning_rates = parse_float_overrides(args.lr_overrides)
    if min(batch_sizes.values()) < 1 or min(learning_rates.values()) <= 0:
        raise ValueError('batch和lr必须为正数。')
    data_digest = hashlib.sha256(args.input.read_bytes()).hexdigest()
    code_digest = hashlib.sha256(Path(__file__).with_name('train_real_sensor_field_holdout.py').read_bytes()).hexdigest()
    init_digest = hashlib.sha256(args.lift_init_checkpoint.read_bytes()).hexdigest() if args.lift_init_checkpoint else ''
    if args.lift_init_checkpoint is not None and not args.lift_init_checkpoint.is_file():
        raise FileNotFoundError(
            f"LIFT初始化checkpoint不存在：{args.lift_init_checkpoint}"
        )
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
                    done_path = run_dir / "DONE"
                    failed_path = run_dir / "FAILED"
                    print(f"\n===== [{task_index}/{total}] {name} =====", flush=True)
                    run_dir.mkdir(parents=True, exist_ok=True)
                    command = [
                        sys.executable, "-u", str(Path(__file__).with_name('train_real_sensor_field_holdout.py')),
                        "--input", str(args.input),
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
                        '--input-fill', args.input_fill, '--resume',
                        '--progress-every', str(args.progress_every),
                    ]
                    if args.save_predictions:
                        command.append("--save-predictions")
                    if model == "lift" and args.lift_init_checkpoint is not None:
                        command.extend([
                            "--init-checkpoint", str(args.lift_init_checkpoint)
                        ])
                    request = command[3:].copy()
                    for flag in ('--batch-size', '--progress-every'):
                        position = request.index(flag)
                        request[position+1] = '<runtime>'
                    identity = dict(command=request, input_sha256=data_digest, code_sha256=code_digest,
                                    init_sha256=init_digest if model == 'lift' else '')
                    request_path = run_dir / 'request.json'
                    if request_path.exists():
                        previous = json.loads(request_path.read_text(encoding='utf-8'))
                        if verify_request(previous, identity, args.allow_code_update):
                            audit_path = run_dir / f'code_update_{time.time_ns()}.json'
                            audit_path.write_text(json.dumps(dict(previous=previous, current=identity,
                                reason='explicit_allow_code_update'), ensure_ascii=False, indent=2), encoding='utf-8')
                            print(f'[Code Update] keeping existing results/checkpoints; audit={audit_path}', flush=True)
                    elif summary_path.exists() or (run_dir / 'config.json').exists():
                        raise ValueError(f'检测到旧协议结果，请使用新的输出目录：{run_dir}')
                    request_path.write_text(json.dumps(identity, ensure_ascii=False, indent=2), encoding='utf-8')
                    if done_path.is_file() and summary_path.is_file():
                        row = read_one(summary_path)
                        if row.get('protocol') != 'field_readout_train_scale' or not Path(row['checkpoint']).is_file():
                            raise ValueError(f'完成标记对应的结果/权重不完整：{run_dir}')
                        row['status'] = 'skipped_done'
                        rows.append(row)
                        write_csv(args.outdir / 'all_summary.csv', rows)
                        print(f'[SKIP] {name}', flush=True)
                        continue
                    (run_dir / "command.txt").write_text(
                        " ".join(command), encoding="utf-8"
                    )
                    batch_pos = command.index('--batch-size') + 1
                    requested_batch = int(command[batch_pos])
                    effective_path = run_dir / 'effective_batch.json'
                    if effective_path.exists():
                        command[batch_pos] = str(starting_batch_size(requested_batch, json.loads(effective_path.read_text(encoding='utf-8'))))
                    while True:
                        print(f'[Batch] {name}: requested={requested_batch}, actual={command[batch_pos]}', flush=True)
                        log_path = run_dir / f'train_attempt_{time.time_ns()}.log'
                        code = stream_command(command, log_path)
                        tail = log_path.read_text(encoding='utf-8', errors='replace').lower()
                        oom = 'out of memory' in tail and ('cuda' in tail or 'cudnn' in tail)
                        current_batch = int(command[batch_pos])
                        if code == 0 or not oom or current_batch == 1:
                            break
                        command[batch_pos] = str(max(1, current_batch // 2))
                        effective_path.write_text(json.dumps({'requested_batch_size': requested_batch, 'batch_size': int(command[batch_pos])}), encoding='utf-8')
                        print(f'[OOM] {name}: batch {current_batch} -> {command[batch_pos]}; resume latest epoch', flush=True)
                    if code == 0 and summary_path.is_file():
                        done_path.write_text("ok\n", encoding="utf-8")
                        row = read_one(summary_path)
                        row["status"] = "done"
                        rows.append(row)
                    else:
                        failed_path.write_text(
                            f"exit_code={code}\n", encoding="utf-8"
                        )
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
                            raise RuntimeError(f"实验失败：{name}，日志见 {log_path}")
                    write_csv(args.outdir / 'all_summary.csv', rows)

    write_csv(args.outdir / "all_summary.csv", rows)
    paper_rows = aggregate(
        rows, models, observed_counts, len(seeds) * len(mask_seeds)
    )
    write_csv(args.outdir / "paper_mean_std.csv", paper_rows)
    write_csv(args.outdir / 'paper_metrics.csv', paper_rows)
    print(f"\n[Done] raw={args.outdir / 'all_summary.csv'}", flush=True)
    print(f"[Done] paper={args.outdir / 'paper_mean_std.csv'}", flush=True)


if __name__ == "__main__":
    main()
