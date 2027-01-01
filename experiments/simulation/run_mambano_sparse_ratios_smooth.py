import argparse
import csv
import shlex
import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path
from statistics import median


from datasets.splits import read_partition

DATA_DIR = Path("data")
BASE_OUTDIR = Path("runs/lift")
BASE_VIZDIR = Path("runs/figures")

RATIOS = [
    ("0p5pct", "0.5pct"),
    ("1pct", "1pct"),
    ("2pct", "2pct"),
    ("5pct", "5pct"),
    ("10pct", "10pct"),
    ("15pct", "15pct"),
    ("20pct", "20pct"),
]


CALIBRATION_CANDIDATES = [
    ("weak", 0.0005, 0.00020),
    ("middle", 0.0050, 0.00200),
    ("strong", 0.0500, 0.02000),
]


def build_base_cmd(args: argparse.Namespace) -> list[str]:
    return [
        sys.executable, "-u", "train.py",
        "--algo", "mambano",
        "--mambano-backbone", args.mambano_backbone,
        "--grid-size", str(args.grid_size),
        "--epochs", str(args.epochs),
        "--training-samples", str(args.training_samples),
        "--batch-size", str(args.batch_size),
        "--grad-accum-steps", str(args.grad_accum_steps),
        "--seq_len", str(args.seq_len),
        "--stride", str(args.stride),
        "--num-workers", str(args.num_workers),
        "--embed-dim", str(args.embed_dim),
        "--depth", str(args.depth),
        "--lr", str(args.lr),
        "--weight-decay", str(args.weight_decay),
        "--warmup-epochs", str(args.warmup_epochs),
        "--pde-dx", str(args.pde_dx),
        "--pde-dy", str(args.pde_dy),
        "--pde-dt", str(args.pde_dt),
        "--pde-diffusivity", str(args.pde_diffusivity),
        "--pde-warmup", str(args.pde_warmup),
        "--pde-weight", str(args.pde_weight),
        "--diff-start-epoch", str(args.diff_start_epoch),
        "--diff-warmup-epochs", str(args.diff_warmup_epochs),
        "--diff-weight", str(args.diff_weight),
        "--diffusion-checkpoint", str(args.diffusion_checkpoint),
        "--src-loss-weight", str(args.src_loss_weight),
        "--src-gauss-sigma", str(args.src_gauss_sigma),
        "--grad-clip", str(args.grad_clip),
        "--c-activation", args.c_activation,
        "--loss-all-weight", str(args.loss_all_weight),
        "--loss-active-weight", str(args.loss_active_weight),
        "--loss-high-weight", str(args.loss_high_weight),
        "--obs-consistency-weight", str(args.obs_consistency_weight),
        "--tv-weight", str(args.tv_weight),
        "--detail-grad-weight", str(args.detail_grad_weight),
        "--active-grad-weight", str(args.active_grad_weight),
        "--laplacian-weight", str(args.laplacian_weight),
        "--high-conc-weight", str(args.high_conc_weight),
        "--edge-weight", str(args.edge_weight),
        "--range-weight", str(args.range_weight),
        "--active-threshold", str(args.active_threshold),
        "--high-threshold", str(args.high_threshold),
        "--best-metric", args.best_metric,
        "--early-stop-patience", str(args.early_stop_patience),
        "--early-stop-start-epoch", str(args.early_stop_start_epoch),
        "--quality-active-weight", str(args.quality_active_weight),
    ]


def append_summary(summary_path: Path, line: str) -> None:
    with open(summary_path, "a", encoding="utf-8") as summary:
        summary.write(line + "\n")


def dataset_path(data_dir: Path, ratio_file_name: str) -> Path:
    return data_dir / f"avbp_structured_dataset_128_sparse_{ratio_file_name}.h5"


def training_record(command, data_root):
    partition = read_partition(data_root)
    prefix = f"LIFT_SPLIT_POLICY={partition['policy']}"
    return f"{prefix} {shlex.join(command)}\n# membership: {partition['membership_sha256']}\n"


def prepare_diffusion_prior(args: argparse.Namespace, summary_path: Path) -> None:
    checkpoint_path = Path(args.diffusion_checkpoint)
    if checkpoint_path.is_file():
        append_summary(summary_path, f"[DIFFUSION-REUSE] checkpoint={checkpoint_path}")
        return
    if not args.train_diffusion_if_missing:
        raise FileNotFoundError(f"找不到 smooth Diffusion Prior checkpoint: {checkpoint_path}")

    pretrain_data = dataset_path(args.data_dir, args.diffusion_pretrain_ratio_file)
    if not pretrain_data.is_file():
        raise FileNotFoundError(f"扩散预训练数据文件不存在: {pretrain_data}")
    command = [
        sys.executable, "-u", "-m", "experiments.simulation.train_diffusion_prior_avbp",
        "--data-root", str(pretrain_data),
        "--outdir", str(checkpoint_path.parent),
        "--best-filename", checkpoint_path.name,
        "--latest-filename", f"latest_{checkpoint_path.name.removeprefix('best_')}",
        "--grid-size", str(args.grid_size),
        "--training-samples", str(args.training_samples),
        "--batch-size", str(args.diffusion_batch_size),
        "--seq_len", str(args.seq_len),
        "--stride", str(args.stride),
        "--num-workers", str(args.num_workers),
        "--epochs", str(args.diffusion_epochs),
    ]
    print(f"[Diffusion] pretrain on smooth data: {pretrain_data}", flush=True)
    append_summary(summary_path, f"[DIFFUSION-START] data={pretrain_data} checkpoint={checkpoint_path}")
    retcode = subprocess.call(command)
    if retcode != 0 or not checkpoint_path.is_file():
        raise RuntimeError(f"扩散先验训练失败或缺少权重: code={retcode}, checkpoint={checkpoint_path}")
    append_summary(summary_path, f"[DIFFUSION-OK] checkpoint={checkpoint_path}")


def calibration_score(row: dict[str, str], anchors: dict[str, float], active_weight: float) -> float:
    return (
        float(row["val_RMSE"]) / anchors["rmse"]
        + float(row["val_MAE"]) / anchors["mae"]
        + float(row["val_GradRMSE"]) / anchors["grad_rmse"]
        + (1.0 - float(row["val_SSIM"])) / anchors["ssim_gap"]
        + active_weight * float(row["val_Active_RMSE"]) / anchors["active_rmse"]
    ) / (4.0 + active_weight)


def prior_contribution_ratios(row: dict[str, str]) -> tuple[float, float]:
    data_loss = max(abs(float(row["train_data_loss"])), 1e-12)
    pde_ratio = abs(float(row["train_pde_weighted"])) / data_loss
    diff_ratio = abs(float(row["train_diff_weighted"])) / data_loss
    return pde_ratio, diff_ratio


def stable_candidate_summary(
    name: str,
    pde_weight: float,
    diff_weight: float,
    rows: list[dict[str, str]],
    args: argparse.Namespace,
) -> dict[str, object]:
    stable_start = max(
        args.calibration_pde_warmup,
        args.calibration_diff_start_epoch + args.calibration_diff_warmup_epochs,
    )
    stable_rows = [row for row in rows if int(row["epoch"]) >= stable_start]
    tail_rows = stable_rows[-args.calibration_tail_epochs:]
    if len(tail_rows) < args.calibration_tail_epochs:
        raise RuntimeError(
            f"校准配置 {name} 在 PDE/Diffusion 完全启用后不足 "
            f"{args.calibration_tail_epochs} 轮；请增加 --calibration-epochs。"
        )
    pde_ratios = [prior_contribution_ratios(row)[0] for row in tail_rows]
    diff_ratios = [prior_contribution_ratios(row)[1] for row in tail_rows]
    pde_median = median(pde_ratios)
    diff_median = median(diff_ratios)
    meaningful = (
        args.min_prior_contribution_ratio <= pde_median <= args.max_prior_contribution_ratio
        and args.min_prior_contribution_ratio <= diff_median <= args.max_prior_contribution_ratio
    )
    metric_keys = (
        "val_RMSE",
        "val_MAE",
        "val_GradRMSE",
        "val_SSIM",
        "val_Active_RMSE",
        "train_data_loss",
        "train_pde_weighted",
        "train_diff_weighted",
    )
    median_row = {
        key: f"{median(float(row[key]) for row in tail_rows):.12g}"
        for key in metric_keys
    }
    return (
        {
            "name": name,
            "pde": pde_weight,
            "diff": diff_weight,
            "rows": tail_rows,
            "median_row": median_row,
            "pde_ratio_median": pde_median,
            "diff_ratio_median": diff_median,
            "meaningful": meaningful,
        }
    )


def calibrate_weights(args: argparse.Namespace, summary_path: Path) -> tuple[float, float]:
    data_root = dataset_path(args.data_dir, args.calibration_ratio_file)
    if not data_root.exists():
        raise FileNotFoundError(f"校准数据文件不存在: {data_root}")

    candidate_summaries: list[dict[str, object]] = []
    calibration_root = args.outdir / "_calibration"
    print(f"[Calibration] ratio={args.calibration_ratio_label} | candidates={len(CALIBRATION_CANDIDATES)}", flush=True)
    for name, pde_weight, diff_weight in CALIBRATION_CANDIDATES:
        pilot_args = argparse.Namespace(**vars(args))
        pilot_args.epochs = args.calibration_epochs
        pilot_args.pde_weight = pde_weight
        pilot_args.diff_weight = diff_weight
        pilot_args.pde_warmup = args.calibration_pde_warmup
        pilot_args.diff_start_epoch = args.calibration_diff_start_epoch
        pilot_args.diff_warmup_epochs = args.calibration_diff_warmup_epochs
        pilot_args.early_stop_patience = 0
        pilot_args.early_stop_start_epoch = args.calibration_epochs + 1
        run_name = f"calibrate_{name}_{args.calibration_ratio_file}"
        candidate_dir = calibration_root / name
        checkpoint_dir = candidate_dir / "checkpoints"
        log_path = candidate_dir / run_name / "log.csv"
        command_path = candidate_dir / "train_command.txt"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        command = build_base_cmd(pilot_args) + [
            "--skip-final-test",
            "--data-root", str(data_root),
            "--outdir", str(candidate_dir),
            "--run-name", run_name,
            "--checkpoint-dir", str(checkpoint_dir),
        ]
        command_text = training_record(command, data_root)
        reusable_log = (
            log_path.exists()
            and command_path.exists()
            and command_path.read_text(encoding="utf-8") == command_text
        )
        if not reusable_log:
            print(
                f"[Calibration] {name}: pde={pde_weight:g} diff={diff_weight:g} epochs={pilot_args.epochs}",
                flush=True,
            )
            command_path.write_text(command_text, encoding="utf-8")
            retcode = subprocess.call(command)
            if retcode != 0:
                raise RuntimeError(f"校准训练失败: {name}, code={retcode}")

        with open(log_path, "r", encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        summary = stable_candidate_summary(name, pde_weight, diff_weight, rows, args)
        candidate_summaries.append(summary)
        status = "eligible" if summary["meaningful"] else "rejected"
        summary_line = (
            f"[Calibration-{status}] {name} pde={pde_weight:g} diff={diff_weight:g} "
            f"tail={args.calibration_tail_epochs} "
            f"median_ratio(pde/diff)={summary['pde_ratio_median']:.6g}/"
            f"{summary['diff_ratio_median']:.6g}"
        )
        print(summary_line, flush=True)
        append_summary(summary_path, summary_line)

    eligible_candidates = [item for item in candidate_summaries if item["meaningful"]]
    if not eligible_candidates:
        raise RuntimeError(
            "三组校准在先验完全启用后的稳定期均不满足贡献门槛；已停止正式训练。"
            "请查看 summary.txt 与 _calibration 下日志后调整候选范围。"
        )

    anchors = {
        "rmse": min(float(item["median_row"]["val_RMSE"]) for item in eligible_candidates),
        "mae": min(float(item["median_row"]["val_MAE"]) for item in eligible_candidates),
        "grad_rmse": min(float(item["median_row"]["val_GradRMSE"]) for item in eligible_candidates),
        "ssim_gap": max(
            1.0 - max(float(item["median_row"]["val_SSIM"]) for item in eligible_candidates),
            1e-8,
        ),
        "active_rmse": min(float(item["median_row"]["val_Active_RMSE"]) for item in eligible_candidates),
    }
    winner_summary = min(
        eligible_candidates,
        key=lambda item: calibration_score(item["median_row"], anchors, args.quality_active_weight),
    )
    winner_row = winner_summary["median_row"]
    selected_pde = float(winner_summary["pde"])
    selected_diff = float(winner_summary["diff"])
    message = (
        f"[Calibration-Selected] {winner_summary['name']} stable_tail_median "
        f"pde={selected_pde:g} diff={selected_diff:g} "
        f"RMSE={winner_row['val_RMSE']} MAE={winner_row['val_MAE']} "
        f"GradRMSE={winner_row['val_GradRMSE']} SSIM={winner_row['val_SSIM']} "
        f"ActiveRMSE={winner_row['val_Active_RMSE']} "
        f"weighted(data/pde/diff)={winner_row['train_data_loss']}/"
        f"{winner_row['train_pde_weighted']}/{winner_row['train_diff_weighted']} "
        f"tail_median_ratio(pde/diff)={winner_summary['pde_ratio_median']:.6g}/"
        f"{winner_summary['diff_ratio_median']:.6g}"
    )
    print(message, flush=True)
    append_summary(summary_path, message)
    (args.outdir / "selected_loss_weights.txt").write_text(message + "\n", encoding="utf-8")
    return selected_pde, selected_diff


def run_visualization(
    ratio_label: str,
    data_root: Path,
    checkpoint_path: Path,
    viz_outdir: Path,
    num_samples: int,
    time_indices: str,
    show_sensors: bool,
    summary_path: Path,
    base_args: argparse.Namespace,
) -> bool:
    viz_outdir.mkdir(parents=True, exist_ok=True)
    viz_command_path = viz_outdir / "visualization_command.txt"
    viz_done_flag = viz_outdir / "VIZ_DONE"
    viz_failed_flag = viz_outdir / "VIZ_FAILED"
    command = [
        sys.executable, "-u", "-m", "visualization.viz_avbp",
        "--data-path", str(data_root),
        "--checkpoint", str(checkpoint_path),
        "--mambano-backbone", base_args.mambano_backbone,
        "--c-activation", base_args.c_activation,
        "--grid-size", str(base_args.grid_size),
        "--seq-len", str(base_args.seq_len),
        "--training-samples", str(base_args.training_samples),
        "--embed-dim", str(base_args.embed_dim),
        "--outdir", str(viz_outdir),
        "--num-samples", str(num_samples),
        "--time-indices", time_indices,
        "--num-workers", "0",
    ]
    if show_sensors:
        command.append("--show-sensors")

    print(f"[MambaNO Smooth] visualize: {ratio_label} | checkpoint={checkpoint_path}", flush=True)
    viz_command_path.write_text(" ".join(command) + "\n", encoding="utf-8")
    viz_failed_flag.unlink(missing_ok=True)
    retcode = subprocess.call(command)
    if retcode == 0:
        viz_done_flag.write_text(f"done at {datetime.now()}\ncheckpoint={checkpoint_path}\n", encoding="utf-8")
        append_summary(summary_path, f"[VIZ-OK] {ratio_label} checkpoint={checkpoint_path}")
        return True

    viz_failed_flag.write_text(f"failed at {datetime.now()}\ncode={retcode}\n", encoding="utf-8")
    append_summary(summary_path, f"[VIZ-FAIL] {ratio_label} code={retcode}")
    print(f"[MambaNO Smooth] visualization failed: {ratio_label}, code={retcode}.", flush=True)
    return False


def run_one(
    index: int,
    total: int,
    ratio_file_name: str,
    ratio_label: str,
    data_dir: Path,
    base_outdir: Path,
    base_vizdir: Path,
    num_viz_samples: int,
    viz_time_indices: str,
    show_sensors: bool,
    summary_path: Path,
    base_args: argparse.Namespace,
) -> bool:
    data_root = dataset_path(data_dir, ratio_file_name)
    outdir = base_outdir / ratio_label
    checkpoint_dir = outdir / "checkpoints"
    viz_outdir = base_vizdir / ratio_label
    outdir.mkdir(parents=True, exist_ok=True)

    command_path = outdir / "train_command.txt"
    train_done_flag = outdir / "TRAIN_DONE"
    done_flag = outdir / "DONE"
    failed_flag = outdir / "FAILED"
    run_name = f"mambano_smooth_{base_args.mambano_backbone}_{ratio_file_name}"
    quality_checkpoint = checkpoint_dir / f"best_{run_name}.pth"
    cmd = build_base_cmd(base_args) + [
        "--data-root", str(data_root),
        "--outdir", str(outdir),
        "--run-name", run_name,
        "--checkpoint-dir", str(checkpoint_dir),
    ]
    if not data_root.exists():
        msg = f"dataset not found: {data_root}"
        failed_flag.write_text(msg + "\n", encoding="utf-8")
        append_summary(summary_path, f"[FAIL] {ratio_label} missing dataset")
        print(f"[MambaNO Smooth] {msg}. Continue next.", flush=True)
        return False

    command_text = training_record(cmd, data_root)
    if quality_checkpoint.exists() and (
        not command_path.exists() or command_path.read_text(encoding="utf-8") != command_text
    ):
        raise ValueError(f"Existing checkpoint has a different command or split; choose a new --outdir: {outdir}")
    reusable_training = (
        train_done_flag.exists()
        and quality_checkpoint.exists()
        and command_path.exists()
        and command_path.read_text(encoding="utf-8") == command_text
    )

    if done_flag.exists() and (viz_outdir / "VIZ_DONE").exists() and reusable_training:
        print(f"[MambaNO Smooth] skip completed: {ratio_label}", flush=True)
        append_summary(summary_path, f"[SKIP] {ratio_label} already done")
        return True

    if not reusable_training:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        print("\n" + "=" * 80, flush=True)
        print(f"[MambaNO Smooth] {index}/{total}: {ratio_label}", flush=True)
        print(f"[MambaNO Smooth] data: {data_root}", flush=True)
        print(f"[MambaNO Smooth] outdir: {outdir}", flush=True)
        print(f"[MambaNO Smooth] viz: {viz_outdir}", flush=True)
        print(" ".join(cmd), flush=True)
        print("=" * 80, flush=True)

        failed_flag.unlink(missing_ok=True)
        command_path.write_text(command_text, encoding="utf-8")

        started_at = datetime.now()
        try:
            retcode = subprocess.call(cmd)
        except KeyboardInterrupt:
            raise
        except Exception:
            error_text = traceback.format_exc()
            failed_flag.write_text(f"failed at {datetime.now()}\n\n{error_text}", encoding="utf-8")
            append_summary(summary_path, f"[TRAIN-FAIL] {ratio_label} exception")
            print(f"[MambaNO Smooth] training crashed: {ratio_label}. Continue next.", flush=True)
            return False

        if retcode != 0:
            failed_flag.write_text(f"failed at {datetime.now()}\nstarted at {started_at}\ncode={retcode}\n", encoding="utf-8")
            append_summary(summary_path, f"[TRAIN-FAIL] {ratio_label} code={retcode}")
            print(f"[MambaNO Smooth] training failed: {ratio_label}, code={retcode}. Continue next.", flush=True)
            return False
        if not quality_checkpoint.exists():
            failed_flag.write_text(f"training finished but missing checkpoint: {quality_checkpoint}\n", encoding="utf-8")
            append_summary(summary_path, f"[TRAIN-FAIL] {ratio_label} missing checkpoint")
            print(f"[MambaNO Smooth] missing checkpoint after training: {quality_checkpoint}", flush=True)
            return False

        train_done_flag.write_text(f"done at {datetime.now()}\nstarted at {started_at}\n", encoding="utf-8")
        append_summary(summary_path, f"[TRAIN-OK] {ratio_label}")
    else:
        print(f"[MambaNO Smooth] reuse trained checkpoint: {ratio_label}", flush=True)

    selected_checkpoint = quality_checkpoint

    try:
        viz_ok = run_visualization(
            ratio_label=ratio_label,
            data_root=data_root,
            checkpoint_path=selected_checkpoint,
            viz_outdir=viz_outdir,
            num_samples=num_viz_samples,
            time_indices=viz_time_indices,
            show_sensors=show_sensors,
            summary_path=summary_path,
            base_args=base_args,
        )
    except KeyboardInterrupt:
        raise
    except Exception:
        error_text = traceback.format_exc()
        (viz_outdir / "VIZ_FAILED").write_text(f"failed at {datetime.now()}\n\n{error_text}", encoding="utf-8")
        append_summary(summary_path, f"[VIZ-FAIL] {ratio_label} exception")
        print(f"[MambaNO Smooth] visualization crashed: {ratio_label}. Continue next.", flush=True)
        return False
    if not viz_ok:
        return False

    done_flag.write_text(
        f"done at {datetime.now()}\ncheckpoint={selected_checkpoint}\nviz={viz_outdir}\n",
        encoding="utf-8",
    )
    append_summary(summary_path, f"[OK] {ratio_label} checkpoint={selected_checkpoint} viz={viz_outdir}")
    print(f"[MambaNO Smooth] finished training and visualization: {ratio_label}", flush=True)
    return True


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(fromfile_prefix_chars="@")
    parser.convert_arg_line_to_args = shlex.split
    parser.add_argument(
        "--ratios",
        nargs="+",
        default=[ratio_label for _, ratio_label in RATIOS],
        choices=[ratio_label for _, ratio_label in RATIOS],
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--outdir", type=Path, default=BASE_OUTDIR)
    parser.add_argument("--viz-outdir", type=Path, default=BASE_VIZDIR)
    parser.add_argument("--num-viz-samples", type=int, default=10)
    parser.add_argument("--viz-time-indices", default="0,2,4,7")
    parser.add_argument("--show-sensors", action="store_true")
    parser.add_argument("--mambano-backbone", type=str, default="modified", choices=["stable", "modified"])
    parser.add_argument("--grid-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--training-samples", type=int, default=4048)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--embed-dim", type=int, default=32)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--pde-dx", type=float, default=1.5748)
    parser.add_argument("--pde-dy", type=float, default=1.5748)
    parser.add_argument("--pde-dt", type=float, default=1.0)
    parser.add_argument("--pde-diffusivity", type=float, default=0.1)
    parser.add_argument("--pde-weight", type=float, default=0.04)
    parser.add_argument("--pde-warmup", type=int, default=20)
    parser.add_argument("--diff-weight", type=float, default=0.02)
    parser.add_argument("--diff-start-epoch", type=int, default=20)
    parser.add_argument("--diff-warmup-epochs", type=int, default=10)
    parser.add_argument(
        "--diffusion-checkpoint",
        type=str,
        default="checkpoints/best_diffusion_prior.pth",
    )
    parser.add_argument("--train-diffusion-if-missing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--diffusion-pretrain-ratio-file", default="1pct")
    parser.add_argument("--diffusion-epochs", type=int, default=120)
    parser.add_argument("--diffusion-batch-size", type=int, default=8)
    parser.add_argument("--src-loss-weight", type=float, default=0.05)
    parser.add_argument("--src-gauss-sigma", type=float, default=3.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--c-activation", type=str, default="identity", choices=["identity", "sigmoid", "softplus"])
    parser.add_argument("--loss-all-weight", type=float, default=0.35)
    parser.add_argument("--loss-active-weight", type=float, default=0.65)
    parser.add_argument("--loss-high-weight", type=float, default=0.05)
    parser.add_argument("--obs-consistency-weight", type=float, default=0.0)
    parser.add_argument("--tv-weight", type=float, default=0.0)
    parser.add_argument("--detail-grad-weight", type=float, default=0.05)
    parser.add_argument("--active-grad-weight", type=float, default=0.0)
    parser.add_argument("--laplacian-weight", type=float, default=0.0)
    parser.add_argument("--high-conc-weight", type=float, default=0.0)
    parser.add_argument("--edge-weight", type=float, default=1.0)
    parser.add_argument("--range-weight", type=float, default=0.1)
    parser.add_argument("--active-threshold", type=float, default=0.005)
    parser.add_argument("--high-threshold", type=float, default=0.02)
    parser.add_argument("--best-metric", type=str, default="quality", choices=["quality", "rmse", "active_rmse", "high_rmse"])
    parser.add_argument("--quality-active-weight", type=float, default=0.5)
    parser.add_argument("--early-stop-patience", type=int, default=25)
    parser.add_argument("--early-stop-start-epoch", type=int, default=35)
    parser.add_argument("--calibrate-first", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--calibration-ratio-file", default="1pct")
    parser.add_argument("--calibration-ratio-label", default="1pct")
    parser.add_argument("--calibration-epochs", type=int, default=30)
    parser.add_argument("--calibration-pde-warmup", type=int, default=8)
    parser.add_argument("--calibration-diff-start-epoch", type=int, default=10)
    parser.add_argument("--calibration-diff-warmup-epochs", type=int, default=5)
    parser.add_argument("--calibration-tail-epochs", type=int, default=5)
    parser.add_argument("--min-prior-contribution-ratio", type=float, default=0.001)
    parser.add_argument("--max-prior-contribution-ratio", type=float, default=0.10)
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    selected_ratios = [item for item in RATIOS if item[1] in set(args.ratios)]
    if not args.calibrate_first and (args.pde_weight <= 0 or args.diff_weight <= 0):
        raise ValueError("正式训练要求 pde-weight 和 diff-weight 都大于 0；消融实验请使用单独脚本。")
    if any(pde_weight <= 0 or diff_weight <= 0 for _, pde_weight, diff_weight in CALIBRATION_CANDIDATES):
        raise ValueError("校准候选必须全部启用 PDE 与 Diffusion Prior。")
    if args.min_prior_contribution_ratio <= 0 or args.max_prior_contribution_ratio <= args.min_prior_contribution_ratio:
        raise ValueError("先验贡献门槛配置不合法。")
    stable_start = max(
        args.calibration_pde_warmup,
        args.calibration_diff_start_epoch + args.calibration_diff_warmup_epochs,
    )
    if args.calibration_tail_epochs <= 0 or args.calibration_epochs - stable_start + 1 < args.calibration_tail_epochs:
        raise ValueError("校准轮数不足以覆盖先验完全启用后的稳定统计区间。")
    args.outdir.mkdir(parents=True, exist_ok=True)
    args.viz_outdir.mkdir(parents=True, exist_ok=True)
    summary_path = args.outdir / "summary.txt"
    append_summary(summary_path, f"\n===== started at {datetime.now()} =====")
    prepare_diffusion_prior(args, summary_path)
    if args.calibrate_first:
        args.pde_weight, args.diff_weight = calibrate_weights(args, summary_path)

    print(f"[MambaNO Smooth] total runs = {len(selected_ratios)}", flush=True)
    failures = []
    for index, (ratio_file_name, ratio_label) in enumerate(selected_ratios, start=1):
        try:
            completed = run_one(
                index=index,
                total=len(selected_ratios),
                ratio_file_name=ratio_file_name,
                ratio_label=ratio_label,
                data_dir=args.data_dir,
                base_outdir=args.outdir,
                base_vizdir=args.viz_outdir,
                num_viz_samples=args.num_viz_samples,
                viz_time_indices=args.viz_time_indices,
                show_sensors=args.show_sensors,
                summary_path=summary_path,
                base_args=args,
            )
        except Exception:
            completed = False
            error = traceback.format_exc()
            append_summary(summary_path, f"[FAIL] {ratio_label}\n{error}")
            print(error, file=sys.stderr, flush=True)
        if not completed:
            failures.append(ratio_label)
    if failures:
        raise SystemExit(f"Failed ratios: {', '.join(failures)}. See {summary_path}")

    print(f"\n[MambaNO Smooth] all done. summary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
