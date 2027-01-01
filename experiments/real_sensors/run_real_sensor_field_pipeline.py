from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path


def format_duration(seconds: float) -> str:
    seconds = int(seconds)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def run_stage(name: str, command: list[str], log_path: Path) -> None:
    print(f"\n===== [Stage] {name} =====", flush=True)
    print("[Command] " + " ".join(command), flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with log_path.open("a", encoding="utf-8") as log:
        log.write('\n[RESTART/STAGE] ' + name + '\n')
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
        code = process.wait()
    elapsed = format_duration(time.time() - started)
    if code != 0:
        raise RuntimeError(f"阶段失败：{name}，code={code}，elapsed={elapsed}，log={log_path}")
    print(f"[Stage Done] {name} | elapsed={elapsed}", flush=True)


def experiment_command(args: argparse.Namespace, outdir: Path, *, smoke: bool) -> list[str]:
    command = [
        sys.executable,
        "-u",
        "experiments/real_sensors/run_real_sensor_field_holdout_all.py",
        "--input", str(args.input),
        "--outdir", str(outdir),
        "--models", args.models,
        "--observed-counts", "8" if smoke else args.observed_counts,
        "--seeds", "42" if smoke else args.seeds,
        "--mask-seeds", "0" if smoke else args.mask_seeds,
        "--grid-size", str(args.grid_size),
        "--seq-len", str(args.seq_len),
        "--stride", str(512 if smoke else args.stride),
        "--eval-stride", str(512 if smoke else args.eval_stride),
        "--epochs", str(2 if smoke else args.epochs),
        "--batch-size-overrides", args.batch_size_overrides,
        "--lr-overrides", args.lr_overrides,
        "--embed-dim", str(args.embed_dim),
        "--depth", str(args.depth),
        "--modes", str(args.modes),
        "--weight-decay", str(args.weight_decay),
        "--loss", args.loss,
        "--delta-loss-weight", str(args.delta_loss_weight),
        "--observed-loss-weight", str(args.observed_loss_weight),
        "--early-stop-start-epoch", str(args.early_stop_start_epoch),
        "--early-stop-patience", str(args.early_stop_patience),
        "--num-workers", str(args.num_workers),
        "--device", args.device,
        "--amp" if args.amp else "--no-amp",
        "--stop-on-fail",
        '--input-fill', args.input_fill,
    ]
    if args.save_predictions:
        command.append("--save-predictions")
    if args.lift_init_checkpoint is not None:
        command.extend(["--lift-init-checkpoint", str(args.lift_init_checkpoint)])
    if args.allow_code_update:
        command.append('--allow-code-update')
    return command


def visualization_command(args: argparse.Namespace, run_dir: Path, outdir: Path,
                          observed_count: int) -> list[str]:
    return [
        sys.executable,
        "-u",
        "visualization/viz_real_sensor_field_holdout.py",
        "--input", str(args.input),
        "--summary", str(run_dir / "all_summary.csv"),
        "--outdir", str(outdir),
        "--observed-count", str(observed_count),
        "--seed", str(args.figure_seed),
        "--mask-seed", str(args.figure_mask_seed),
        "--sample-index", "0",
        "--device", args.device,
    ]


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate held-out sensor response models.",
        fromfile_prefix_chars="@",
    )
    parser.convert_arg_line_to_args = shlex.split
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--outroot", type=Path, required=True)
    parser.add_argument("--lift-init-checkpoint", type=Path, default=None)
    parser.add_argument("--models", default="lift,lmo,recfno,resnet")
    parser.add_argument("--observed-counts", default="8,5,3")
    parser.add_argument("--seeds", default="42")
    parser.add_argument("--mask-seeds", default="0")
    parser.add_argument("--grid-size", type=int, default=128)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--eval-stride", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size-overrides", default="lift=16,lmo=8,recfno=16,resnet=32")
    parser.add_argument("--lr-overrides", default="lift=0.0002,lmo=0.0005,recfno=0.001,resnet=0.001")
    parser.add_argument("--embed-dim", type=int, default=32)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--modes", type=int, default=16)
    parser.add_argument("--weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--loss", choices=["huber", "l1", "mse"], default="huber")
    parser.add_argument("--delta-loss-weight", type=float, default=0.8)
    parser.add_argument("--observed-loss-weight", type=float, default=0.05)
    parser.add_argument("--early-stop-start-epoch", type=int, default=20)
    parser.add_argument("--early-stop-patience", type=int, default=15)
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--figure-seed", type=int, default=None)
    parser.add_argument("--figure-mask-seed", type=int, default=None)
    parser.add_argument("--skip-smoke", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--input-fill', choices=['sparse', 'idw'], default='idw')
    parser.add_argument('--allow-code-update', action='store_true')
    parser.add_argument("--skip-visualization", action="store_true")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    seeds = [int(x) for x in args.seeds.split(',')]
    masks = [int(x) for x in args.mask_seeds.split(',')]
    args.figure_seed = seeds[0] if args.figure_seed is None else args.figure_seed
    args.figure_mask_seed = masks[0] if args.figure_mask_seed is None else args.figure_mask_seed
    if args.figure_seed not in seeds or args.figure_mask_seed not in masks:
        raise ValueError('画图seed/mask必须在本轮训练列表中。')
    print(f'[Plan] {len(args.models.split(","))*len(args.observed_counts.split(","))*len(seeds)*len(masks)} training runs; max_epochs={args.epochs}; input_fill={args.input_fill}', flush=True)

    if not args.input.is_file():
        raise FileNotFoundError(f"输入CSV不存在：{args.input}")
    if args.lift_init_checkpoint is not None and not args.lift_init_checkpoint.is_file():
        raise FileNotFoundError(f"LIFT初始化权重不存在：{args.lift_init_checkpoint}")
    args.outroot.mkdir(parents=True, exist_ok=True)
    for stale_marker in (args.outroot / "PIPELINE_DONE", args.outroot / "PIPELINE_FAILED"):
        if stale_marker.exists():
            stale_marker.unlink()
    log_dir = args.outroot / "_pipeline_logs"
    started = time.time()
    status = {
        "status": "running",
        "started_at_unix": started,
        "input": str(args.input),
        "lift_init_checkpoint": str(args.lift_init_checkpoint or ""),
    }
    (args.outroot / "PIPELINE_STATUS.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    try:
        preflight = [
            sys.executable,
            "-c",
            (
                "import torch,timm,mamba_ssm; "
                "from MambaNOModule_gas import MambaNO; "
                "from models.LMO_Gas import LMOForGas; "
                "from models.RecFNO_Gas import RecFNOModel; "
                "from models.extra_baselines import ResNetBaseline; "
                "assert torch.cuda.is_available(), 'CUDA unavailable'; "
                "print('CUDA_AND_MODEL_IMPORTS_OK',torch.cuda.get_device_name(0))"
            ),
        ]
        run_stage("preflight", preflight, log_dir / "00_preflight.log")
        if not args.skip_smoke:
            run_stage(
                "smoke_all_models",
                experiment_command(args, args.outroot / "smoke", smoke=True),
                log_dir / "01_smoke.log",
            )
        run_dir = args.outroot / "runs"
        run_stage(
            "full_multiseed_training",
            experiment_command(args, run_dir, smoke=False),
            log_dir / "02_training.log",
        )
        if not args.skip_visualization:
            for observed_count in [int(x) for x in args.observed_counts.split(',')]:
                run_stage(
                    f"result_figures_obs{observed_count}",
                    visualization_command(
                        args, run_dir, args.outroot / "figures" / "result", observed_count,
                    ),
                    log_dir / f"03_result_obs{observed_count}.log",
                )
        status.update({
            "status": "complete",
            "elapsed_seconds": time.time() - started,
            "summary": str(run_dir / "all_summary.csv"),
            "paper_mean_std": str(run_dir / "paper_mean_std.csv"),
        })
        (args.outroot / "PIPELINE_DONE").write_text("ok\n", encoding="utf-8")
    except Exception as error:
        status.update({
            "status": "failed",
            "elapsed_seconds": time.time() - started,
            "error": str(error),
        })
        (args.outroot / "PIPELINE_FAILED").write_text(
            str(error) + "\n", encoding="utf-8"
        )
        raise
    finally:
        (args.outroot / "PIPELINE_STATUS.json").write_text(
            json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("\n[Pipeline Status] " + json.dumps(status, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
