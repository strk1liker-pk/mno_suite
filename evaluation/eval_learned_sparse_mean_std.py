from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import torch

from datasets.paths import add_data_options, sample_path
from datasets.splits import check_partition
from train import (
    evaluation_concentration,
    sample_metrics,
    build_loaders,
    build_model,
    forward_model,
)


PRESET_ARCH = {
    "lift": ("mambano", 32, 8),
    "ours": ("mambano", 32, 8),
    "mambano": ("mambano", 32, 8),
    "lmo": ("lmo", 32, 8),
    "ff-pinn": ("pinn", 128, 6),
    "pinn": ("pinn", 128, 6),
    "recfno": ("recfno", 64, 8),
    "convlstm": ("convlstm", 64, 8),
    "lstm": ("convlstm", 64, 8),
    "pfs": ("pfs", 64, 8),
    "unet": ("unet", 48, 8),
    "u-net": ("unet", 48, 8),
    "resnet": ("resnet", 64, 10),
    "fno": ("fno", 64, 6),
    "deeponet": ("deeponet", 128, 8),
    "cno": ("cno", 32, 3),
}

METRIC_KEYS = [
    "MSE",
    "RMSE",
    "MAE",
    "GradRMSE",
    "GradRMSE_unit",
    "SSIM",
    "Active_RMSE",
    "Active_MAE",
    "Active_Rel_L1",
    "High_RMSE",
    "Crop_SSIM",
    "R2",
]


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{seconds:02d}s"
    if minutes:
        return f"{minutes}m{seconds:02d}s"
    return f"{seconds}s"


def finite_values(values: list[float]) -> list[float]:
    return [float(value) for value in values if math.isfinite(float(value))]


def mean_values(values: list[float]) -> float:
    clean = finite_values(values)
    return sum(clean) / len(clean) if clean else float("nan")


def std_values(values: list[float]) -> float:
    clean = finite_values(values)
    if len(clean) <= 1:
        return float("nan")
    mean = sum(clean) / len(clean)
    return math.sqrt(sum((value - mean) ** 2 for value in clean) / (len(clean) - 1))


def clean_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        key.replace("module.", "", 1) if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }


def load_checkpoint(path: Path, device: torch.device) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {path}")
    blob = torch.load(str(path), map_location=device, weights_only=True)
    if isinstance(blob, dict) and isinstance(blob.get("state_dict"), dict):
        state_dict = blob["state_dict"]
        meta = dict(blob)
    elif isinstance(blob, dict):
        state_dict = blob
        meta = {}
    else:
        raise TypeError(f"Unsupported checkpoint type: {type(blob).__name__}")
    return clean_state_dict(state_dict), meta


def load_resolution_transfer_state(
    model: torch.nn.Module,
    state_dict: dict[str, torch.Tensor],
) -> tuple[object, list[str]]:
    """Rebuild only nonlearned buffers determined by the grid size."""
    model_state = model.state_dict()
    derived_suffixes = ("lno_grid", "up_filter", "down_filter")
    filtered: dict[str, torch.Tensor] = {}
    skipped: list[str] = []
    bad_shapes: list[str] = []
    unexpected = sorted(set(state_dict) - set(model_state))
    if unexpected:
        raise RuntimeError(f"Unexpected checkpoint parameters: {unexpected[:8]}")

    for key, value in state_dict.items():
        target = model_state[key]
        if key.endswith(derived_suffixes):
            skipped.append(key)
            continue
        if value.shape == target.shape:
            filtered[key] = value
            continue
        bad_shapes.append(f"{key}: checkpoint={tuple(value.shape)} target={tuple(target.shape)}")

    if bad_shapes:
        raise RuntimeError(
            "Incompatible learned parameters: " + "; ".join(bad_shapes[:8])
        )
    result = model.load_state_dict(filtered, strict=False)
    missing = sorted(getattr(result, "missing_keys", []))
    if missing != sorted(skipped):
        raise RuntimeError(f"Unexpected missing parameters: missing={missing[:8]} skipped={skipped[:8]}")
    return result, skipped


def resolve_arch(args: argparse.Namespace, ckpt_meta: dict[str, object], max_sensors: int) -> tuple[str, dict[str, object]]:
    preset = args.preset.lower()
    preset_algo, preset_embed, preset_depth = PRESET_ARCH.get(preset, (args.algo, args.embed_dim, args.depth))
    saved_algo = ckpt_meta.get("algo")
    requested_algo = args.algo or preset_algo
    aliases = {"lstm": "convlstm", "u-net": "unet", "mno": "mambano", "ff-pinn": "pinn"}
    if not requested_algo:
        raise ValueError(f"Unknown preset: {preset}")
    if saved_algo and aliases.get(requested_algo, requested_algo) != aliases.get(saved_algo, saved_algo):
        raise ValueError(f"Requested model {requested_algo} differs from checkpoint {saved_algo}")
    algo = requested_algo
    embed_dim = args.embed_dim if args.embed_dim is not None else preset_embed
    depth = args.depth if args.depth is not None else preset_depth

    arch = {
        "embed_dim": embed_dim,
        "depth": depth,
        "obs_val_in_dim": args.obs_val_dim,
        "max_sensors": max_sensors,
        "conv_integration": "dw_sep",
        "lno_mode": "attn",
        "mambano_backbone": args.mambano_backbone,
        **{key: True if getattr(args, key) is None else getattr(args, key)
           for key in ("use_gcn", "use_scan", "use_convgru")},
    }
    saved_arch = ckpt_meta.get("arch")
    if isinstance(saved_arch, dict):
        for key in ("use_gcn", "use_scan", "use_convgru"):
            requested = getattr(args, key)
            if requested is not None and saved_arch.get(key, True) != requested:
                raise ValueError(f"{key} conflicts with the saved model")
        arch.update(saved_arch)
    arch["max_sensors"] = max_sensors
    return algo, arch


def progress_message(
    args: argparse.Namespace,
    done: int,
    total: int,
    started_at: float,
    rows: list[dict[str, float | int | str]],
) -> str:
    elapsed = time.time() - started_at
    speed = done / max(elapsed, 1e-12)
    eta = (total - done) / max(speed, 1e-12)
    rmse_avg = mean_values([float(item["RMSE"]) for item in rows]) if rows else float("nan")
    return (
        f"[Eval] {args.ratio}/{args.model_name or args.preset}/{args.split} "
        f"samples={done}/{total} ({done / max(total, 1):.1%}) "
        f"speed={speed:.2f} samples/s RMSE(avg)={rmse_avg:.6f} "
        f"elapsed={format_duration(elapsed)} eta={format_duration(eta)}"
    )


def resolve_device(args: argparse.Namespace) -> torch.device:
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Select --device cpu for CPU-compatible models.")
    if device.type != "cuda" and args.preset.lower() in {"ours", "mambano", "lift"}:
        raise RuntimeError("LIFT requires CUDA selective scan")
    return device


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", default="ours", help="Architecture preset (e.g. lift, fno, resnet).")
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--algo", default=None)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--ratio", default="1pct")
    add_data_options(parser)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--expect-pde-weight", type=float)
    parser.add_argument("--expect-diff-weight", type=float)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--grid-size", type=int, default=128)
    parser.add_argument("--training-samples", type=int, default=0)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--embed-dim", type=int, default=None)
    parser.add_argument("--depth", type=int, default=None)
    parser.add_argument("--obs-val-dim", type=int, default=3)
    parser.add_argument("--mambano-backbone", default="modified", choices=["stable", "modified"])
    parser.add_argument("--use-gcn", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--use-scan",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Spatial scan setting if absent from the checkpoint.",
    )
    parser.add_argument(
        "--use-convgru",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="ConvGRU setting if absent from the checkpoint.",
    )
    parser.add_argument("--c-activation", choices=["identity", "sigmoid", "softplus"])
    parser.add_argument("--active-threshold", type=float, default=0.005)
    parser.add_argument("--high-threshold", type=float, default=0.02)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument(
        "--resolution-transfer",
        action="store_true",
        help="Allow transfer to another grid by rebuilding size-dependent buffers.",
    )
    parser.add_argument("--device", default="cuda", help="Evaluation device. LIFT requires CUDA.")
    args = parser.parse_args()

    data_root = sample_path(args.data_dir, args.ratio, args.data_template,
                            data_root=args.data_root, grid_size=args.grid_size)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    if any((outdir / name).exists() for name in ("per_sample_metrics.csv", "summary_mean_std.csv")):
        raise FileExistsError(f"Evaluation already exists. Select a fresh --outdir: {outdir}")

    device = resolve_device(args)
    print(f"[Device] {device}", flush=True)
    print(f"[Data] {data_root}", flush=True)
    print(f"[Checkpoint] {args.checkpoint}", flush=True)
    print(
        f"[Stage] build_loaders start | split={args.split} batch_size={args.batch_size} "
        f"num_workers={args.num_workers}",
        flush=True,
    )

    _train_loader, val_loader, test_loader = build_loaders(
        batch_size=args.batch_size,
        training_samples=args.training_samples,
        grid_size=args.grid_size,
        data_root=str(data_root),
        num_workers=args.num_workers,
        stride=args.stride,
        seq_len=args.seq_len,
    )
    print("[Stage] build_loaders done", flush=True)
    loader = val_loader if args.split == "val" else test_loader
    total_samples = len(loader.dataset)
    if args.max_samples > 0:
        total_samples = min(total_samples, args.max_samples)

    print("[Stage] read first batch", flush=True)
    first_batch = next(iter(loader))
    max_sensors = int(first_batch[2].shape[2])
    print(f"[Stage] first batch ready | max_sensors={max_sensors}", flush=True)
    print("[Stage] load checkpoint", flush=True)
    state_dict, ckpt_meta = load_checkpoint(Path(args.checkpoint), device)
    check_partition(ckpt_meta, loader.dataset.data_partition)
    protocol = ckpt_meta.get("protocol", {})
    for key in ("pde_weight", "diff_weight"):
        expected = getattr(args, f"expect_{key}")
        if expected is not None and protocol.get(key) != expected:
            raise ValueError(f"Expected {key}={expected}, checkpoint records {protocol.get(key)}")
    for key in ("seq_len", "stride", "c_activation"):
        value = getattr(args, key)
        if value is not None and key in protocol and protocol[key] != value:
            raise ValueError(f"Evaluation {key}={value} differs from checkpoint {protocol[key]}")
    args.c_activation = args.c_activation or protocol.get("c_activation", "identity")
    algo, arch = resolve_arch(args, ckpt_meta, max_sensors)
    print(f"[Stage] build model | algo={algo} arch={arch}", flush=True)
    model = build_model(algo, in_ch=4, out_ch=1, grid_size=args.grid_size, arch=arch, device=device)
    if args.resolution_transfer:
        result, skipped_buffers = load_resolution_transfer_state(model, state_dict)
        print(
            f"[ResolutionTransfer] source_grid={ckpt_meta.get('grid_size', 'unknown')} "
            f"target_grid={args.grid_size} rebuilt_buffers={len(skipped_buffers)}",
            flush=True,
        )
    else:
        result = model.load_state_dict(state_dict, strict=True)
    print(
        f"[Load] algo={algo} missing={len(getattr(result, 'missing_keys', []))} "
        f"unexpected={len(getattr(result, 'unexpected_keys', []))}",
        flush=True,
    )
    model.eval()
    print(f"[Stage] eval loop start | total_samples={total_samples}", flush=True)

    rows: list[dict[str, float | int | str]] = []
    started_at = time.time()
    with torch.no_grad():
        for _batch_idx, batch in enumerate(loader):
            if args.max_samples > 0 and len(rows) >= args.max_samples:
                break
            pred_c, _pred_src, _src_is_logit, target, _obs_bundle, *_ = forward_model(
                model,
                batch,
                device,
                need_obs_dim=arch["obs_val_in_dim"],
            )
            pred_c = evaluation_concentration(pred_c, args.c_activation)
            y_c = target[:, :, :1].contiguous() if target.dim() == 5 else target
            if not torch.isfinite(y_c).all():
                raise FloatingPointError("Nonfinite concentration target")
            if pred_c.shape != y_c.shape:
                raise ValueError(f"Prediction {pred_c.shape} and target {y_c.shape} differ")
            current_batch = int(pred_c.shape[0])
            for item_idx in range(current_batch):
                if args.max_samples > 0 and len(rows) >= args.max_samples:
                    break
                metrics = sample_metrics(
                    pred_c[item_idx : item_idx + 1],
                    y_c[item_idx : item_idx + 1],
                    args.active_threshold,
                    args.high_threshold,
                )
                row: dict[str, float | int | str] = {
                    "sample_index": len(rows),
                    **loader.dataset.window_identity(len(rows)),
                    "ratio": args.ratio,
                    "split": args.split,
                    "model": args.model_name or args.preset,
                    "algo": algo,
                }
                row.update(metrics)
                rows.append(row)

            done = len(rows)
            if args.progress_every > 0 and (done == 1 or done % args.progress_every == 0 or done == total_samples):
                print(progress_message(args, done, total_samples, started_at, rows), flush=True)

    if not rows:
        raise RuntimeError("No samples evaluated.")

    per_sample_path = outdir / "per_sample_metrics.csv"
    with open(per_sample_path, "x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary: dict[str, float | int | str] = {
        "ratio": args.ratio,
        "split": args.split,
        "split_policy": loader.dataset.data_partition["policy"],
        "membership_sha256": loader.dataset.data_partition["membership_sha256"],
        "statistical_unit": "record_window",
        "c_activation": args.c_activation,
        "pde_weight": protocol.get("pde_weight", ""),
        "diff_weight": protocol.get("diff_weight", ""),
        "seq_len": args.seq_len,
        "stride": args.stride,
        "model": args.model_name or args.preset,
        "algo": algo,
        "samples": len(rows),
        "expected_samples": len(loader.dataset),
        "sample_count_ok": "yes" if len(rows) == len(loader.dataset) else "no",
        "load_mode": "resolution_transfer" if args.resolution_transfer else "strict",
        "missing_keys": len(result.missing_keys),
        "unexpected_keys": len(result.unexpected_keys),
        "checkpoint": str(Path(args.checkpoint)),
        "data_root": str(data_root),
        "grid_size": args.grid_size,
        "checkpoint_grid_size": ckpt_meta.get("grid_size", ""),
        "resolution_transfer": "yes" if args.resolution_transfer else "no",
    }
    for key in METRIC_KEYS:
        values = [float(row[key]) for row in rows]
        summary[f"{key}_count"] = len(finite_values(values))
        summary[f"{key}_mean"] = mean_values(values)
        summary[f"{key}_std"] = std_values(values)

    summary_path = outdir / "summary_mean_std.csv"
    with open(summary_path, "x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)

    print(f"[Saved] per-sample: {per_sample_path}", flush=True)
    print(f"[Saved] summary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
