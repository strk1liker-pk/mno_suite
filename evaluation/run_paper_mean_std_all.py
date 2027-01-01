from __future__ import annotations

import argparse
import csv
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path


DATA_DIR = Path("data")
OURS_ROOT = Path("runs/lift")
EXTENDED_ROOT = Path("runs_avbp/extended_baselines_v2")
CHECKPOINT_ROOT = Path("checkpoints")
CORE_BASELINES_ROOT = Path("runs_avbp/baselines_smooth_sigma1p0_v1")
OUTDIR = Path("runs_avbp/paper_mean_std")

FINAL_VIZ_OURS_CKPT = OURS_ROOT / "1pct/checkpoints/best_mambano_smooth_modified_1pct.pth"

RATIO_FILES = {
    "0.5pct": "0p5pct",
    "1pct": "1pct",
    "2pct": "2pct",
    "5pct": "5pct",
    "10pct": "10pct",
    "15pct": "15pct",
    "20pct": "20pct",
}


@dataclass(frozen=True)
class LearnedSpec:
    name: str
    preset: str
    checkpoint: Path
    ratio: str
    embed_dim: int | None = None
    depth: int | None = None


TRAINABLE_ARCH = {
    "pfs": ("pfs", 64, 8),
    "unet": ("unet", 48, 8),
    "resnet": ("resnet", 64, 10),
    "fno": ("fno", 64, 6),
    "deeponet": ("deeponet", 128, 8),
    "cno": ("cno", 32, 3),
}

CORE_BASELINE_ARCH = {
    "lmo": ("lmo", "lmo", 32, 8),
    "ff-pinn": ("pinn", "pinn", 128, 6),
    "recfno": ("recfno", "recfno", 64, 8),
    "convlstm": ("lstm", "lstm", 64, 8),
}

MODEL_INITIAL_BATCH_SIZE = {
    "ours": 16,
    "mambano": 16,
    "lmo": 64,
    "ff-pinn": 64,
    "pinn": 64,
    "recfno": 96,
    "convlstm": 128,
    "lstm": 128,
    "pfs": 128,
    "unet": 96,
    "u-net": 96,
    "resnet": 96,
    "fno": 96,
    "deeponet": 128,
    "cno": 128,
}


OOM_PATTERNS = (
    "cuda out of memory",
    "torch.cuda.outofmemoryerror",
    "cublas_status_alloc_failed",
    "cudnn_status_alloc_failed",
)


def has_oom_text(text: str) -> bool:
    lower = text.lower()
    return any(pattern in lower for pattern in OOM_PATTERNS)


def enqueue_output(stream, output_queue: queue.Queue[str]) -> None:
    try:
        for line in iter(stream.readline, ""):
            output_queue.put(line)
    finally:
        stream.close()


def dataset_path(data_dir: Path, ratio: str) -> Path:
    return data_dir / f"avbp_structured_dataset_128_sparse_{RATIO_FILES[ratio]}.h5"


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{seconds:02d}s"
    if minutes:
        return f"{minutes}m{seconds:02d}s"
    return f"{seconds}s"


def parse_batch_size_overrides(items: list[str]) -> dict[str, int]:
    overrides: dict[str, int] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--eval-batch-size-overrides 格式应为 model=value，收到: {item}")
        name, value = item.split("=", maxsplit=1)
        name = name.strip().lower()
        batch_size = int(value)
        if batch_size <= 0:
            raise ValueError(f"{name} 的 batch size 必须大于 0。")
        overrides[name] = batch_size
    return overrides


def initial_batch_size(args: argparse.Namespace, spec: LearnedSpec, overrides: dict[str, int]) -> int:
    candidates = [spec.name.lower(), spec.preset.lower()]
    for name in candidates:
        if name in overrides:
            return overrides[name]
    if args.use_model_batch_size:
        for name in candidates:
            if name in MODEL_INITIAL_BATCH_SIZE:
                return MODEL_INITIAL_BATCH_SIZE[name]
    return args.eval_batch_size


def run_command(
    command: list[str],
    dry_run: bool,
    heartbeat_seconds: int = 30,
    log_path: Path | None = None,
) -> tuple[int, bool]:
    print("[RUN]", " ".join(command), flush=True)
    if dry_run:
        return 0, False
    started_at = time.time()
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
    log_stream = open(log_path, "w", encoding="utf-8") if log_path is not None else None
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    output_queue: queue.Queue[str] = queue.Queue()
    assert process.stdout is not None
    reader = threading.Thread(target=enqueue_output, args=(process.stdout, output_queue), daemon=True)
    reader.start()
    oom_detected = False
    last_heartbeat = time.time()
    while True:
        while True:
            try:
                line = output_queue.get_nowait()
            except queue.Empty:
                break
            print(line, end="", flush=True)
            if log_stream is not None:
                log_stream.write(line)
                log_stream.flush()
            if has_oom_text(line):
                oom_detected = True
        return_code = process.poll()
        if return_code is not None:
            reader.join(timeout=1)
            while True:
                try:
                    line = output_queue.get_nowait()
                except queue.Empty:
                    break
                print(line, end="", flush=True)
                if log_stream is not None:
                    log_stream.write(line)
                    log_stream.flush()
                if has_oom_text(line):
                    oom_detected = True
            if log_stream is not None:
                log_stream.close()
            return return_code, oom_detected
        now = time.time()
        if now - last_heartbeat >= max(1, heartbeat_seconds):
            print(
                f"[Heartbeat] subprocess still running | elapsed={format_duration(now - started_at)}",
                flush=True,
            )
            last_heartbeat = now
        time.sleep(0.25)


def eval_learned_command(args: argparse.Namespace, spec: LearnedSpec, batch_size: int) -> list[str]:
    outdir = args.outdir / spec.ratio / spec.name
    command = [
        sys.executable,
        "-u",
        "evaluation/eval_learned_sparse_mean_std.py",
        "--split",
        args.split,
        "--ratio",
        spec.ratio,
        "--data-root",
        str(dataset_path(args.data_dir, spec.ratio)),
        "--model-name",
        spec.name,
        "--preset",
        spec.preset,
        "--checkpoint",
        str(spec.checkpoint),
        "--outdir",
        str(outdir),
        "--training-samples",
        str(args.training_samples),
        "--seq-len",
        str(args.seq_len),
        "--stride",
        str(args.stride),
        "--num-workers",
        str(args.num_workers),
        "--batch-size",
        str(batch_size),
        "--progress-every",
        str(args.progress_every),
        "--device",
        args.device,
    ]
    if spec.embed_dim is not None:
        command += ["--embed-dim", str(spec.embed_dim)]
    if spec.depth is not None:
        command += ["--depth", str(spec.depth)]
    if args.max_samples > 0:
        command += ["--max-samples", str(args.max_samples)]
    return command


def collect_ours(args: argparse.Namespace) -> list[LearnedSpec]:
    specs = []
    for ratio in args.ours_ratios:
        ratio_file = RATIO_FILES[ratio]
        if ratio == "1pct" and args.use_final_viz_1pct:
            ckpt = args.final_viz_ours_ckpt
        else:
            ckpt = args.ours_root / ratio / "checkpoints" / f"best_mambano_smooth_modified_{ratio_file}.pth"
        specs.append(LearnedSpec("ours", "ours", ckpt, ratio, args.ours_embed_dim, args.ours_depth))
    return specs


def resolve_core_baseline_checkpoint(args: argparse.Namespace, ratio: str, model: str, algo: str) -> Path:
    if ratio == "1pct" and args.use_final_viz_core_1pct:
        option = {"ff-pinn": "pinn", "convlstm": "lstm"}.get(model, model)
        explicit = getattr(args, f"final_viz_{option}_ckpt")
        if explicit is not None:
            return explicit
    run_parent = args.core_root / ratio / model
    candidates = set((run_parent / "checkpoints").glob(f"best_{algo}_g128_*.pth"))
    for run in run_parent.glob(f"{algo}_g128_*"):
        checkpoint = args.checkpoint_root / f"best_{run.name}.pth"
        if checkpoint.is_file():
            candidates.add(checkpoint)
    if len(candidates) > 1:
        raise ValueError(f"Multiple {model}/{ratio} checkpoints; select one with a manifest")
    return next(iter(candidates), args.checkpoint_root / f"best_{algo}_{ratio}.pth")


def collect_core_1pct(args: argparse.Namespace) -> list[LearnedSpec]:
    specs = []
    for ratio in args.core_ratios:
        for model in args.core_models:
            preset, algo, embed_dim, depth = CORE_BASELINE_ARCH[model]
            ckpt = resolve_core_baseline_checkpoint(args, ratio, model, algo)
            specs.append(LearnedSpec(model, preset, ckpt, ratio, embed_dim, depth))
    return specs


def collect_trainable(args: argparse.Namespace) -> list[LearnedSpec]:
    specs = []
    for ratio in args.trainable_ratios:
        ratio_file = RATIO_FILES[ratio]
        for name in args.trainable_models:
            preset, embed_dim, depth = TRAINABLE_ARCH[name]
            ckpt = (
                args.extended_root
                / "trainable"
                / ratio
                / name
                / "checkpoints"
                / f"best_{name}_{ratio_file}.pth"
            )
            specs.append(LearnedSpec(name, preset, ckpt, ratio, embed_dim, depth))
    return specs


def collect_manifest(args: argparse.Namespace) -> list[LearnedSpec]:
    if args.manifest is None:
        return []
    specs: list[LearnedSpec] = []
    with open(args.manifest, "r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    wanted_ratios = set(args.manifest_ratios)
    wanted_models = set(args.manifest_models) if args.manifest_models else None
    for row in rows:
        ratio = row.get("ratio", "")
        model = row.get("model", "")
        preset = row.get("preset", model)
        group = row.get("group", "")
        if ratio not in wanted_ratios:
            continue
        if wanted_models is not None and model not in wanted_models:
            continue
        if preset in {"traditional", "external"} or group in {"traditional", "external-learned"}:
            print(f"[SKIP] manifest entry is not handled by generic learned evaluator: {ratio}/{model}", flush=True)
            continue
        path = (row.get("checkpoint") or "").strip()
        if not path:
            raise ValueError(f"Missing checkpoint for {model}/{ratio} in {args.manifest}")
        checkpoint = Path(path)
        embed_text = row.get("arch_embed_dim", "") or row.get("embed_dim", "")
        depth_text = row.get("arch_depth", "") or row.get("depth", "")
        embed_dim = int(embed_text) if embed_text.strip().isdigit() else None
        depth = int(depth_text) if depth_text.strip().isdigit() else None
        specs.append(
            LearnedSpec(
                name=model,
                preset=preset,
                checkpoint=checkpoint,
                ratio=ratio,
                embed_dim=embed_dim,
                depth=depth,
            )
        )
    return specs


def run_traditional(args: argparse.Namespace) -> int:
    command = [
        sys.executable,
        "-u",
        "evaluation/eval_traditional_sparse_baselines.py",
        "--ratios",
        *args.traditional_ratios,
        "--methods",
        *args.traditional_methods,
        "--data-dir",
        str(args.data_dir),
        "--outdir",
        str(args.extended_root / "traditional"),
        "--split",
        args.split,
        "--training-samples",
        str(args.training_samples),
        "--seq-len",
        str(args.seq_len),
        "--stride",
        str(args.stride),
        "--num-workers",
        str(args.num_workers),
        "--progress-every",
        str(args.progress_every),
    ]
    if args.max_samples > 0:
        command += ["--max-samples", str(args.max_samples)]
    code, _oom = run_command(command, args.dry_run, heartbeat_seconds=args.heartbeat_every)
    return code


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--ours-root", type=Path, default=OURS_ROOT)
    parser.add_argument("--extended-root", type=Path, default=EXTENDED_ROOT)
    parser.add_argument("--core-root", type=Path, default=CORE_BASELINES_ROOT)
    parser.add_argument("--checkpoint-root", type=Path, default=CHECKPOINT_ROOT)
    parser.add_argument("--outdir", type=Path, default=OUTDIR)
    parser.add_argument("--use-final-viz-1pct", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--use-final-viz-core-1pct", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--final-viz-ours-ckpt", type=Path, default=FINAL_VIZ_OURS_CKPT)
    parser.add_argument("--final-viz-lmo-ckpt", type=Path)
    parser.add_argument("--final-viz-pinn-ckpt", type=Path)
    parser.add_argument("--final-viz-recfno-ckpt", type=Path)
    parser.add_argument("--final-viz-lstm-ckpt", type=Path)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--training-samples", type=int, default=4048)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--use-model-batch-size", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--eval-batch-size-overrides",
        nargs="*",
        default=[],
        help="临时覆盖某个模型评估初始 batch size，例如 ours=16 fno=64。",
    )
    parser.add_argument("--min-eval-batch-size", type=int, default=1)
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--heartbeat-every", type=int, default=30)
    parser.add_argument("--device", default="cuda", help="学习模型评估设备。默认 cuda；Ours/MambaNO 不能使用 cpu。")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-missing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--manifest", type=Path, help="Checkpoint CSV with ratio, model, checkpoint and optional preset, group, embed_dim, depth.")
    parser.add_argument(
        "--manifest-ratios",
        nargs="+",
        default=["0.5pct", "1pct", "2pct", "5pct", "10pct", "15pct", "20pct"],
        choices=list(RATIO_FILES),
    )
    parser.add_argument("--manifest-models", nargs="+", default=None)
    parser.add_argument("--run-manifest", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--run-ours", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-trainable", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-core-1pct", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-traditional", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--ours-ratios",
        nargs="+",
        default=["0.5pct", "1pct", "2pct", "5pct", "10pct", "15pct", "20pct"],
        choices=list(RATIO_FILES),
    )
    parser.add_argument("--ours-embed-dim", type=int, default=32)
    parser.add_argument("--ours-depth", type=int, default=8)
    parser.add_argument("--core-ratios", nargs="+", default=["0.5pct", "1pct", "2pct"], choices=["0.5pct", "1pct", "2pct"])
    parser.add_argument("--core-models", nargs="+", default=list(CORE_BASELINE_ARCH), choices=list(CORE_BASELINE_ARCH))
    parser.add_argument("--trainable-ratios", nargs="+", default=["0.5pct", "1pct", "2pct"], choices=list(RATIO_FILES))
    parser.add_argument("--trainable-models", nargs="+", default=list(TRAINABLE_ARCH), choices=list(TRAINABLE_ARCH))
    parser.add_argument("--traditional-ratios", nargs="+", default=["0.5pct", "1pct", "2pct"], choices=["0.5pct", "1pct", "2pct"])
    parser.add_argument("--traditional-methods", nargs="+", default=["nearest", "linear", "cubic", "idw", "rbf", "gpr"])
    args = parser.parse_args()

    if args.eval_batch_size <= 0:
        raise ValueError("--eval-batch-size 必须大于 0。")
    if args.min_eval_batch_size <= 0:
        raise ValueError("--min-eval-batch-size 必须大于 0。")
    if args.min_eval_batch_size > args.eval_batch_size:
        print(
            "[Warn] --min-eval-batch-size 大于 --eval-batch-size；"
            "若启用按模型 batch size，实际会按每个模型初始值检查。",
            flush=True,
        )
    batch_size_overrides = parse_batch_size_overrides(args.eval_batch_size_overrides)

    args.outdir.mkdir(parents=True, exist_ok=True)
    specs: list[LearnedSpec] = []
    if args.run_manifest:
        specs.extend(collect_manifest(args))
    if args.run_ours:
        specs.extend(collect_ours(args))
    if args.run_trainable:
        specs.extend(collect_trainable(args))
    if args.run_core_1pct:
        specs.extend(collect_core_1pct(args))

    failures: list[str] = []
    print(f"[Plan] learned_models={len(specs)} traditional={args.run_traditional}", flush=True)
    for index, spec in enumerate(specs, start=1):
        if not spec.checkpoint.is_file():
            message = f"missing checkpoint: {spec.ratio}/{spec.name} -> {spec.checkpoint}"
            if args.skip_missing:
                print(f"[SKIP] {message}", flush=True)
                continue
            raise FileNotFoundError(message)
        start_batch_size = initial_batch_size(args, spec, batch_size_overrides)
        batch_size = start_batch_size
        min_batch_size = min(args.min_eval_batch_size, start_batch_size)
        attempt = 1
        while True:
            print(
                f"[Task] learned {index}/{len(specs)} | ratio={spec.ratio} model={spec.name} "
                f"attempt={attempt} batch_size={batch_size}",
                flush=True,
            )
            log_path = (
                args.outdir
                / "_subprocess_logs"
                / f"{spec.ratio}_{spec.name}_attempt{attempt}_bs{batch_size}.log"
            )
            code, oom_detected = run_command(
                eval_learned_command(args, spec, batch_size),
                args.dry_run,
                heartbeat_seconds=args.heartbeat_every,
                log_path=log_path,
            )
            if code == 0:
                if batch_size != start_batch_size:
                    print(
                        f"[OK] {spec.ratio}/{spec.name} finished with reduced batch_size={batch_size}",
                        flush=True,
                    )
                break
            if oom_detected and batch_size > min_batch_size:
                next_batch_size = max(min_batch_size, batch_size // 2)
                if next_batch_size == batch_size:
                    next_batch_size = batch_size - 1
                print(
                    f"[OOM] {spec.ratio}/{spec.name} failed at batch_size={batch_size}; "
                    f"retry with batch_size={next_batch_size}",
                    flush=True,
                )
                batch_size = next_batch_size
                attempt += 1
                continue
            if oom_detected:
                failures.append(
                    f"{spec.ratio}/{spec.name}: OOM at min batch_size={batch_size}; log={log_path}"
                )
            else:
                failures.append(f"{spec.ratio}/{spec.name}: code={code}; log={log_path}")
            break

    if args.run_traditional:
        code = run_traditional(args)
        if code != 0:
            failures.append(f"traditional: code={code}")

    if failures:
        raise SystemExit("[FAIL] " + "；".join(failures))
    print(f"[Done] paper mean/std outputs: {args.outdir}", flush=True)


if __name__ == "__main__":
    main()
