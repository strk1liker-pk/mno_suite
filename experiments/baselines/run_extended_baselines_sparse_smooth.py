from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from tqdm import tqdm


DATA_DIR = Path("data")
DEFAULT_OUTDIR = Path("runs_avbp/extended_baselines_v2")

RATIOS = [
    ("0p5pct", "0.5pct"),
    ("1pct", "1pct"),
    ("2pct", "2pct"),
]


@dataclass(frozen=True)
class TrainableBaseline:
    name: str
    algo: str
    batch_size: int
    embed_dim: int = 32
    depth: int = 8


TRAINABLE_BASELINES = [
    TrainableBaseline("pfs", "pfs", batch_size=64, embed_dim=64, depth=8),
    TrainableBaseline("unet", "unet", batch_size=32, embed_dim=48, depth=8),
    TrainableBaseline("resnet", "resnet", batch_size=16, embed_dim=64, depth=10),
    TrainableBaseline("fno", "fno", batch_size=32, embed_dim=64, depth=6),
    TrainableBaseline("deeponet", "deeponet", batch_size=32, embed_dim=128, depth=8),
    TrainableBaseline("cno", "cno", batch_size=64, embed_dim=32, depth=3),
]

TRAINABLE_BASELINE_BY_NAME = {item.name: item for item in TRAINABLE_BASELINES}


def selected_ratios(args: argparse.Namespace) -> list[tuple[str, str]]:
    wanted = set(args.ratios)
    return [item for item in RATIOS if item[1] in wanted]


def selected_trainable_baselines(args: argparse.Namespace) -> list[TrainableBaseline]:
    overrides: dict[str, int] = {}
    for item in args.batch_size_overrides:
        if "=" not in item:
            raise ValueError(f"batch-size-overrides 格式应为 name=value，收到: {item}")
        name, value = item.split("=", maxsplit=1)
        if name not in TRAINABLE_BASELINE_BY_NAME:
            raise ValueError(f"未知 baseline: {name}")
        overrides[name] = int(value)

    baselines = []
    for name in args.trainable_baselines:
        if name not in TRAINABLE_BASELINE_BY_NAME:
            raise ValueError(f"未知 trainable baseline: {name}")
        baseline = TRAINABLE_BASELINE_BY_NAME[name]
        if name in overrides:
            baseline = TrainableBaseline(
                baseline.name,
                baseline.algo,
                batch_size=overrides[name],
                embed_dim=baseline.embed_dim,
                depth=baseline.depth,
            )
        baselines.append(baseline)
    return baselines


def with_batch_size(baseline: TrainableBaseline, batch_size: int) -> TrainableBaseline:
    return TrainableBaseline(
        baseline.name,
        baseline.algo,
        batch_size=batch_size,
        embed_dim=baseline.embed_dim,
        depth=baseline.depth,
    )


def dataset_path(data_dir: Path, ratio_file_name: str) -> Path:
    return data_dir / f"avbp_structured_dataset_128_sparse_{ratio_file_name}.h5"


def append_line(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{seconds:02d}s"
    if minutes:
        return f"{minutes}m{seconds:02d}s"
    return f"{seconds}s"


def oom_in_bytes(data: bytes) -> bool:
    lowered = data.lower()
    return b"cuda out of memory" in lowered or b"torch.cuda.outofmemoryerror" in lowered


def run_with_log(cmd: list[str], log_path: Path) -> tuple[int, bool]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    saw_oom = False
    with open(log_path, "wb") as stream:
        stream.write(("[CMD] " + " ".join(cmd) + "\n\n").encode("utf-8"))
        stream.flush()
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
        )
        assert proc.stdout is not None
        while True:
            chunk = proc.stdout.read(8192)
            if not chunk:
                break
            saw_oom = saw_oom or oom_in_bytes(chunk)
            sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()
            stream.write(chunk)
            stream.flush()
        return proc.wait(), saw_oom


def load_best_quality_row(log_csv: Path) -> dict[str, str]:
    with open(log_csv, "r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise RuntimeError(f"log.csv 为空: {log_csv}")
    best = min(rows, key=lambda row: float(row["val_QualityScore"]))
    return best


def row_value(row: dict[str, str], key: str) -> str:
    if key in row:
        return row[key]
    if key == "val_MSE" and "val_RMSE" in row:
        rmse = float(row["val_RMSE"])
        return f"{rmse * rmse:.8g}"
    return "nan"


def build_train_cmd(
    args: argparse.Namespace,
    ratio_file_name: str,
    ratio_label: str,
    baseline: TrainableBaseline,
    outdir: Path,
    checkpoint_dir: Path,
    run_name: str,
) -> list[str]:
    data_root = dataset_path(Path(args.data_dir), ratio_file_name)
    return [
        sys.executable,
        "-u",
        "train.py",
        "--algo",
        baseline.algo,
        "--grid-size",
        str(args.grid_size),
        "--data-root",
        str(data_root),
        "--epochs",
        str(args.epochs),
        "--training-samples",
        str(args.training_samples),
        "--batch-size",
        str(baseline.batch_size),
        "--grad-accum-steps",
        str(args.grad_accum_steps),
        "--seq_len",
        str(args.seq_len),
        "--stride",
        str(args.stride),
        "--num-workers",
        str(args.num_workers),
        "--embed-dim",
        str(baseline.embed_dim),
        "--depth",
        str(baseline.depth),
        "--lr",
        str(args.lr),
        "--weight-decay",
        str(args.weight_decay),
        "--warmup-epochs",
        str(args.warmup_epochs),
        "--src-loss-weight",
        str(args.src_loss_weight),
        "--src-gauss-sigma",
        str(args.src_gauss_sigma),
        "--grad-clip",
        str(args.grad_clip),
        "--c-activation",
        args.c_activation,
        "--loss-all-weight",
        str(args.loss_all_weight),
        "--loss-active-weight",
        str(args.loss_active_weight),
        "--loss-high-weight",
        str(args.loss_high_weight),
        "--obs-consistency-weight",
        str(args.obs_consistency_weight),
        "--tv-weight",
        str(args.tv_weight),
        "--detail-grad-weight",
        str(args.detail_grad_weight),
        "--active-grad-weight",
        str(args.active_grad_weight),
        "--laplacian-weight",
        str(args.laplacian_weight),
        "--high-conc-weight",
        str(args.high_conc_weight),
        "--edge-weight",
        str(args.edge_weight),
        "--range-weight",
        str(args.range_weight),
        "--active-threshold",
        str(args.active_threshold),
        "--high-threshold",
        str(args.high_threshold),
        "--best-metric",
        "quality",
        "--quality-active-weight",
        str(args.quality_active_weight),
        "--early-stop-patience",
        str(args.early_stop_patience),
        "--early-stop-start-epoch",
        str(args.early_stop_start_epoch),
        "--pde-weight",
        "0",
        "--diff-weight",
        "0",
        "--no-diffusion-prior",
        "--skip-final-test",
        "--force-progress",
        "--outdir",
        str(outdir),
        "--run-name",
        run_name,
        "--checkpoint-dir",
        str(checkpoint_dir),
    ]


def run_trainable(args: argparse.Namespace, summary_path: Path) -> None:
    ratios = selected_ratios(args)
    baselines = selected_trainable_baselines(args)
    print(f"[Trainable] 启动，可训练基线数量={len(baselines)}")
    total = len(ratios) * len(baselines)
    done = 0
    started_at = time.time()
    summary_rows: list[dict[str, str]] = []
    task_bar = tqdm(total=total, desc="Trainable baselines", dynamic_ncols=True)

    for ratio_file_name, ratio_label in ratios:
        for baseline in baselines:
            done += 1
            task_bar.set_description(f"{ratio_label}/{baseline.name}")
            outdir = Path(args.outdir) / "trainable" / ratio_label / baseline.name
            checkpoint_dir = outdir / "checkpoints"
            run_name = f"{baseline.name}_{ratio_file_name}"
            log_csv = outdir / run_name / "log.csv"
            cmd_text = " ".join(build_train_cmd(args, ratio_file_name, ratio_label, baseline, outdir, checkpoint_dir, run_name))
            command_file = outdir / "train_command.txt"
            request_file = outdir / "train_request.txt"
            command_file.parent.mkdir(parents=True, exist_ok=True)

            reuse = (
                log_csv.exists()
                and (
                    request_file.exists()
                    and request_file.read_text(encoding="utf-8") == cmd_text + "\n"
                )
                and (checkpoint_dir / f"best_{run_name}.pth").exists()
            )
            if reuse:
                percent = done / total * 100.0
                print(f"[Trainable] ({done}/{total}, {percent:.1f}%) 复用结果: {ratio_label}/{baseline.name}")
            else:
                elapsed = time.time() - started_at
                avg = elapsed / max(1, done - 1)
                eta = avg * (total - done + 1)
                percent = done / total * 100.0
                print(
                    f"[Trainable] ({done}/{total}, {percent:.1f}%) 开始训练: "
                    f"{ratio_label}/{baseline.name} | batch={baseline.batch_size} | ETA≈{format_duration(eta)}"
                )
                request_file.write_text(cmd_text + "\n", encoding="utf-8")
                batch_size = baseline.batch_size
                ret = 1
                saw_oom = False
                train_log = outdir / "train_subprocess.log"
                attempt = 0
                while True:
                    attempt += 1
                    attempt_baseline = with_batch_size(baseline, batch_size)
                    attempt_cmd = build_train_cmd(
                        args,
                        ratio_file_name,
                        ratio_label,
                        attempt_baseline,
                        outdir,
                        checkpoint_dir,
                        run_name,
                    )
                    command_file.write_text(" ".join(attempt_cmd) + "\n", encoding="utf-8")
                    train_log = outdir / f"train_subprocess_attempt{attempt}_bs{batch_size}.log"
                    ret, saw_oom = run_with_log(attempt_cmd, train_log)
                    if ret == 0:
                        break
                    if not (args.auto_retry_oom and saw_oom and batch_size > args.min_batch_size):
                        break
                    next_batch = max(args.min_batch_size, batch_size // 2)
                    if next_batch == batch_size:
                        break
                    append_line(
                        summary_path,
                        f"[OOM_RETRY] trainable {ratio_label}/{baseline.name} batch={batch_size} -> {next_batch}",
                    )
                    print(
                        f"[Trainable] OOM，自动把 {ratio_label}/{baseline.name} "
                        f"batch {batch_size} 降到 {next_batch} 后重试。"
                    )
                    batch_size = next_batch
                if ret != 0:
                    append_line(summary_path, f"[FAIL] trainable {ratio_label}/{baseline.name} code={ret} log={train_log}")
                    (outdir / "FAILED").write_text(
                        f"failed at {datetime.now()}\ncode={ret}\nlog={train_log}\n",
                        encoding="utf-8",
                    )
                    print(f"[Trainable] 失败，跳过继续: {ratio_label}/{baseline.name} code={ret} | log={train_log}")
                    task_bar.update(1)
                    continue

            try:
                best_row = load_best_quality_row(log_csv)
            except Exception as exc:
                append_line(summary_path, f"[FAIL] trainable {ratio_label}/{baseline.name} summary_error={exc}")
                (outdir / "FAILED").write_text(
                    f"summary failed at {datetime.now()}\n{exc}\n",
                    encoding="utf-8",
                )
                print(f"[Trainable] 指标汇总失败，跳过继续: {ratio_label}/{baseline.name} | {exc}")
                task_bar.update(1)
                continue
            failed_marker = outdir / "FAILED"
            if failed_marker.exists():
                failed_marker.unlink()
            final_cmd_text = command_file.read_text(encoding="utf-8")
            final_batch_size = (
                final_cmd_text.split("--batch-size", 1)[1].split()[0]
                if "--batch-size" in final_cmd_text
                else str(baseline.batch_size)
            )
            summary_rows.append(
                {
                    "ratio": ratio_label,
                    "model": baseline.name,
                    "algo": baseline.algo,
                    "best_epoch": best_row["epoch"],
                    "val_MSE": row_value(best_row, "val_MSE"),
                    "val_RMSE": row_value(best_row, "val_RMSE"),
                    "val_GradRMSE": row_value(best_row, "val_GradRMSE"),
                    "val_SSIM": row_value(best_row, "val_SSIM"),
                    "val_MAE": row_value(best_row, "val_MAE"),
                    "val_Active_RMSE": row_value(best_row, "val_Active_RMSE"),
                    "val_Active_MAE": row_value(best_row, "val_Active_MAE"),
                    "val_Active_Rel_L1": row_value(best_row, "val_Active_Rel_L1"),
                    "val_High_RMSE": row_value(best_row, "val_High_RMSE"),
                    "val_Crop_SSIM": row_value(best_row, "val_Crop_SSIM"),
                    "val_R2": row_value(best_row, "val_R2"),
                    "val_QualityScore": row_value(best_row, "val_QualityScore"),
                    "val_src_bce": row_value(best_row, "val_src_bce"),
                    "val_Src_Dist": row_value(best_row, "val_Src_Dist"),
                    "checkpoint": str(checkpoint_dir / f"best_{run_name}.pth"),
                    "log_csv": str(log_csv),
                    "requested_batch_size": str(baseline.batch_size),
                    "final_batch_size": final_batch_size,
                }
            )
            append_line(summary_path, f"[OK] trainable {ratio_label}/{baseline.name}")
            task_bar.update(1)

    task_bar.close()

    out_csv = Path(args.outdir) / "trainable" / "summary_trainable_quality.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if summary_rows:
        with open(out_csv, "w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"[Trainable] 汇总完成: {out_csv}")
    else:
        append_line(summary_path, "[WARN] trainable no successful runs")
        print("[Trainable] 没有成功完成的可训练基线，未写汇总表。")


def run_traditional(args: argparse.Namespace, summary_path: Path) -> None:
    print("[Traditional] 启动传统插值基线评估")
    ratios = [label for _file_name, label in selected_ratios(args)]
    base_cmd = [
        sys.executable,
        "-u",
        "evaluation/eval_traditional_sparse_baselines.py",
        "--ratios",
        *ratios,
        "--methods",
        "nearest",
        "linear",
        "cubic",
        "idw",
        "rbf",
        "gpr",
        "--data-dir",
        str(args.data_dir),
        "--outdir",
        str(Path(args.outdir) / "traditional"),
        "--grid-size",
        str(args.grid_size),
        "--training-samples",
        str(args.training_samples),
        "--seq-len",
        str(args.seq_len),
        "--stride",
        str(args.stride),
        "--num-workers",
        str(args.traditional_num_workers),
        "--max-samples",
        str(args.traditional_max_samples),
        "--progress-every",
        str(args.traditional_progress_every),
        "--active-threshold",
        str(args.active_threshold),
        "--high-threshold",
        str(args.high_threshold),
    ]
    for split in ("val", "test"):
        cmd = base_cmd + ["--split", split]
        print(f"[Traditional] 评估 split={split}")
        split_log = Path(args.outdir) / "traditional" / f"traditional_{split}_subprocess.log"
        ret, _saw_oom = run_with_log(cmd, split_log)
        if ret != 0:
            append_line(summary_path, f"[FAIL] traditional split={split} code={ret} log={split_log}")
            print(f"[Traditional] split={split} 失败，跳过继续。code={ret} | log={split_log}")
            continue
        append_line(summary_path, f"[OK] traditional split={split}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--ratios", nargs="+", default=["0.5pct", "1pct", "2pct"], choices=[item[1] for item in RATIOS])
    parser.add_argument(
        "--trainable-baselines",
        nargs="+",
        default=[item.name for item in TRAINABLE_BASELINES],
        choices=[item.name for item in TRAINABLE_BASELINES],
    )
    parser.add_argument(
        "--batch-size-overrides",
        nargs="*",
        default=[],
        help="临时覆盖某个模型 batch size，例如 unet=16 fno=32。",
    )
    parser.add_argument("--run-trainable", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-traditional", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--grid-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--training-samples", type=int, default=4048)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--traditional-num-workers", type=int, default=0)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--auto-retry-oom", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--min-batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--src-loss-weight", type=float, default=0.05)
    parser.add_argument("--src-gauss-sigma", type=float, default=3.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--c-activation", type=str, default="identity")
    parser.add_argument("--loss-all-weight", type=float, default=0.25)
    parser.add_argument("--loss-active-weight", type=float, default=1.0)
    parser.add_argument("--loss-high-weight", type=float, default=0.25)
    parser.add_argument("--obs-consistency-weight", type=float, default=0.1)
    parser.add_argument("--tv-weight", type=float, default=0.0)
    parser.add_argument("--detail-grad-weight", type=float, default=0.03)
    parser.add_argument("--active-grad-weight", type=float, default=0.0)
    parser.add_argument("--laplacian-weight", type=float, default=0.0)
    parser.add_argument("--high-conc-weight", type=float, default=0.0)
    parser.add_argument("--edge-weight", type=float, default=0.2)
    parser.add_argument("--range-weight", type=float, default=0.05)
    parser.add_argument("--active-threshold", type=float, default=0.005)
    parser.add_argument("--high-threshold", type=float, default=0.02)
    parser.add_argument("--quality-active-weight", type=float, default=2.0)
    parser.add_argument("--early-stop-patience", type=int, default=20)
    parser.add_argument("--early-stop-start-epoch", type=int, default=40)
    parser.add_argument("--traditional-max-samples", type=int, default=0, help="传统方法评估样本上限，0 表示全量。")
    parser.add_argument("--traditional-progress-every", type=int, default=10, help="传统方法每隔多少个样本打印一次进度。")
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    summary_path = args.outdir / "summary.txt"
    append_line(summary_path, f"===== started at {datetime.now()} =====")

    if args.run_trainable:
        run_trainable(args, summary_path)
    if args.run_traditional:
        run_traditional(args, summary_path)

    append_line(summary_path, f"===== finished at {datetime.now()} =====")
    print(f"[Done] 全部流程结束: {summary_path}")


if __name__ == "__main__":
    main()
