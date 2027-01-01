from __future__ import annotations

import argparse
import csv
import math
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from train import build_loaders, evaluation_concentration, sample_metrics


DATA_DIR = Path("data")
RATIO_FILES = {
    "0.5pct": "0p5pct",
    "1pct": "1pct",
    "2pct": "2pct",
}


def dataset_path(data_dir: Path, ratio_label: str) -> Path:
    return data_dir / f"avbp_structured_dataset_128_sparse_{RATIO_FILES[ratio_label]}.h5"


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{seconds:02d}s"
    if minutes:
        return f"{minutes}m{seconds:02d}s"
    return f"{seconds}s"


def tensor_to_numpy(tensor: torch.Tensor, dtype=np.float32) -> np.ndarray:
    tensor = tensor.detach().cpu()
    return np.asarray(tensor.tolist(), dtype=dtype)


def nanmean_values(values: list[float]) -> float:
    clean = [float(value) for value in values if math.isfinite(float(value))]
    return float(sum(clean) / len(clean)) if clean else float("nan")


def nanstd_values(values: list[float]) -> float:
    clean = [float(value) for value in values if math.isfinite(float(value))]
    if len(clean) <= 1:
        return float("nan")
    mean = sum(clean) / len(clean)
    return float(math.sqrt(sum((value - mean) ** 2 for value in clean) / (len(clean) - 1)))


def traditional_metrics(pred, gt, active_threshold, high_threshold):
    prediction = torch.as_tensor(pred, dtype=torch.float32)[None, :, None]
    target = torch.as_tensor(gt, dtype=torch.float32)[None, :, None]
    return sample_metrics(evaluation_concentration(prediction, "identity"), target,
                          active_threshold, high_threshold)


def idw_predict(points: np.ndarray, values: np.ndarray, grid_xy: np.ndarray, power: float, eps: float) -> np.ndarray:
    diff = grid_xy[:, None, :] - points[None, :, :]
    dist = np.sqrt(np.einsum("...i,...i->...", diff, diff))
    exact = dist < eps
    safe_dist = dist.copy()
    safe_dist[safe_dist < eps] = eps
    weights = 1.0 / safe_dist ** power
    denom = weights @ np.ones(weights.shape[1], dtype=np.float32)
    denom[denom < eps] = eps
    pred = (weights @ values) / denom
    if np.any(exact):
        rows = [idx for idx, row in enumerate(exact.tolist()) if any(row)]
        cols = np.argmax(exact[rows], axis=1)
        pred[rows] = values[cols]
    return pred


def rbf_predict(points: np.ndarray, values: np.ndarray, grid_xy: np.ndarray, length_scale: float, ridge: float) -> np.ndarray:
    diff = points[:, None, :] - points[None, :, :]
    k_train = np.exp(-np.einsum("...i,...i->...", diff, diff) / (2.0 * length_scale * length_scale))
    k_train = k_train + ridge * np.eye(points.shape[0], dtype=np.float32)
    alpha = np.linalg.solve(k_train.astype(np.float32), values.astype(np.float32))
    diff_grid = grid_xy[:, None, :] - points[None, :, :]
    k_grid = np.exp(-np.einsum("...i,...i->...", diff_grid, diff_grid) / (2.0 * length_scale * length_scale))
    return k_grid @ alpha


def nearest_predict(points: np.ndarray, values: np.ndarray, grid_xy: np.ndarray, chunk_size: int = 4096) -> np.ndarray:
    pred_chunks = []
    for start in range(0, grid_xy.shape[0], chunk_size):
        chunk = grid_xy[start : start + chunk_size]
        diff = chunk[:, None, :] - points[None, :, :]
        dist2 = np.einsum("...i,...i->...", diff, diff)
        pred_chunks.append(values[np.argmin(dist2, axis=1)])
    return np.concatenate(pred_chunks, axis=0)


def tri_predict(points: np.ndarray, values: np.ndarray, grid_xy: np.ndarray, method: str) -> np.ndarray:
    import matplotlib.tri as mtri

    triangulation = mtri.Triangulation(points[:, 0], points[:, 1])
    if method == "linear":
        interpolator = mtri.LinearTriInterpolator(triangulation, values)
    elif method == "cubic":
        interpolator = mtri.CubicTriInterpolator(triangulation, values, kind="min_E")
    else:
        raise ValueError(f"未知三角插值方法: {method}")
    interpolated = interpolator(grid_xy[:, 0], grid_xy[:, 1])
    outside = np.ma.getmaskarray(interpolated)
    pred = np.asarray(interpolated, dtype=np.float32)
    if np.any(outside):
        pred[outside] = nearest_predict(points, values, grid_xy[outside])
    return pred


def predict_one(
    method: str,
    coords: np.ndarray,
    values: np.ndarray,
    grid_xy: np.ndarray,
    height: int,
    width: int,
    args: argparse.Namespace,
) -> np.ndarray:
    points = coords.astype(np.float32)
    vals = values.astype(np.float32)
    if method == "idw":
        pred = idw_predict(points, vals, grid_xy, args.idw_power, args.eps)
    elif method == "rbf":
        pred = rbf_predict(points, vals, grid_xy, args.rbf_length_scale, args.rbf_ridge)
    elif method == "gpr":
        pred = rbf_predict(points, vals, grid_xy, args.gpr_length_scale, args.gpr_noise)
    elif method == "nearest":
        pred = nearest_predict(points, vals, grid_xy)
    elif method in {"linear", "cubic"}:
        pred = tri_predict(points, vals, grid_xy, method)
    else:
        raise ValueError(f"未知传统基线: {method}")
    pred = pred.reshape(height, width)
    if not np.isfinite(pred).all():
        raise FloatingPointError(f"Nonfinite {method} prediction")
    pred[pred < 0.0] = 0.0
    pred[pred > 1.0] = 1.0
    return pred.astype(np.float32)


def evaluate_ratio(ratio_label: str, args: argparse.Namespace) -> None:
    data_root = dataset_path(Path(args.data_dir), ratio_label)
    if not data_root.is_file():
        raise FileNotFoundError(f"数据文件不存在: {data_root}")

    _, val_loader, test_loader = build_loaders(
        batch_size=1,
        training_samples=args.training_samples,
        grid_size=args.grid_size,
        data_root=str(data_root),
        num_workers=args.num_workers,
        stride=args.stride,
        seq_len=args.seq_len,
    )
    loader = val_loader if args.split == "val" else test_loader
    total_samples = len(loader.dataset)
    if args.max_samples > 0:
        total_samples = min(total_samples, args.max_samples)
    xs, ys = np.meshgrid(np.arange(args.grid_size, dtype=np.float32), np.arange(args.grid_size, dtype=np.float32))
    grid_xy = np.stack([xs.reshape(-1), ys.reshape(-1)], axis=-1)

    metric_keys = [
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
    rows: list[dict[str, float | int | str]] = []
    failed_methods: list[str] = []
    total_methods = len(args.methods)
    for method_idx, method in enumerate(args.methods, start=1):
        outdir = Path(args.outdir) / ratio_label / method
        ckpt_dir = outdir / "checkpoints"
        outdir.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        error = ""
        method_start = time.time()
        print(
            f"[Traditional] split={args.split} ratio={ratio_label} "
            f"method={method} ({method_idx}/{total_methods}) start | samples={total_samples}",
            flush=True,
        )
        try:
            metrics = []
            per_sample_rows: list[dict[str, float | int | str]] = []
            for sample_idx, batch in enumerate(loader):
                if args.max_samples > 0 and sample_idx >= args.max_samples:
                    break
                conc_seq, obs_pos, val_seq, _wu, _wv, _src_mask, obs_mask = [
                    item if torch.is_tensor(item) else item for item in batch
                ]
                gt = tensor_to_numpy(conc_seq[0, :, 0])
                coords = tensor_to_numpy(obs_pos[0, obs_mask[0].bool()])
                values = tensor_to_numpy(val_seq[0, :, obs_mask[0].bool(), 0])

                pred_frames = []
                for time_idx in range(gt.shape[0]):
                    pred_frames.append(
                        predict_one(method, coords, values[time_idx], grid_xy, args.grid_size, args.grid_size, args)
                    )
                pred = np.stack(pred_frames, axis=0)
                metric_row = traditional_metrics(pred, gt, args.active_threshold, args.high_threshold)
                metrics.append(metric_row)
                per_sample_rows.append(
                    {
                        "ratio": ratio_label,
                        "split": args.split,
                        "method": method,
                        "sample_index": sample_idx,
                        **loader.dataset.window_identity(sample_idx),
                        **metric_row,
                    }
                )
                done = sample_idx + 1
                if args.progress_every > 0 and (done == 1 or done % args.progress_every == 0 or done == total_samples):
                    elapsed = time.time() - method_start
                    samples_per_sec = done / max(elapsed, 1e-12)
                    eta = (total_samples - done) / max(samples_per_sec, 1e-12)
                    print(
                        f"[Traditional] split={args.split} ratio={ratio_label} method={method} "
                        f"samples={done}/{total_samples} ({done / max(total_samples, 1):.1%}) "
                        f"elapsed={format_duration(elapsed)} eta={format_duration(eta)}",
                        flush=True,
                    )
            failed = False
        except Exception as exc:
            metrics = []
            failed = True
            error = repr(exc)
            failed_methods.append(method)
            (outdir / "FAILED").write_text(traceback.format_exc(), encoding="utf-8")
            print(f"[FAIL] {ratio_label}/{method}/{args.split}: {error}")

        row: dict[str, float | int | str] = {
            "ratio": ratio_label,
            "split": args.split,
            "method": method,
            "samples": len(metrics),
            "expected_samples": len(loader.dataset),
            "sample_count_ok": "yes" if len(metrics) == len(loader.dataset) and not failed else "no",
            "split_policy": loader.dataset.data_partition["policy"],
            "membership_sha256": loader.dataset.data_partition["membership_sha256"],
            "status": "failed" if failed else "ok",
            "error": error,
        }
        for key in metric_keys:
            values = [float(item[key]) for item in metrics]
            row[f"{key}_mean"] = nanmean_values(values) if metrics else float("nan")
            row[f"{key}_std"] = nanstd_values(values) if metrics else float("nan")
        if not failed:
            failed_marker = outdir / "FAILED"
            if failed_marker.exists():
                failed_marker.unlink()
            torch.save(
                {
                    "method": method,
                    "ratio": ratio_label,
                    "data_root": str(data_root),
                    "data_partition": loader.dataset.data_partition,
                    "note": "Interpolation settings",
                    "args": vars(args),
                },
                ckpt_dir / f"best_{method}_{ratio_label}.pth",
            )
        method_csv = outdir / f"{method}_{args.split}_metrics.csv"
        with open(method_csv, "w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerow(row)
        per_sample_csv = outdir / f"{method}_{args.split}_per_sample_metrics.csv"
        if per_sample_rows:
            with open(per_sample_csv, "w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(per_sample_rows[0].keys()))
                writer.writeheader()
                writer.writerows(per_sample_rows)
        rows.append(row)
        status_text = "failed" if failed else "ok"
        print(
            f"[Traditional] split={args.split} ratio={ratio_label} method={method} "
            f"done status={status_text} samples={len(metrics)} elapsed={format_duration(time.time() - method_start)}",
            flush=True,
        )

    summary_path = Path(args.outdir) / ratio_label / f"traditional_all_methods_{args.split}_metrics.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[Saved] {ratio_label} -> {summary_path}")
    if failed_methods:
        raise RuntimeError(f"{ratio_label}/{args.split} 传统方法失败: {', '.join(failed_methods)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ratios", nargs="+", default=["0.5pct", "1pct", "2pct"], choices=list(RATIO_FILES))
    parser.add_argument("--methods", nargs="+", default=["nearest", "linear", "cubic", "idw", "rbf", "gpr"])
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--outdir", default="runs_avbp/traditional_smooth_1pct_low")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--grid-size", type=int, default=128)
    parser.add_argument("--training-samples", type=int, default=4048)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=0, help="0 表示评估完整 split；GPR 较慢时可先设小值试跑。")
    parser.add_argument("--progress-every", type=int, default=10, help="传统评估每隔多少个样本打印一次进度；0 表示不打印。")
    parser.add_argument("--active-threshold", type=float, default=0.005)
    parser.add_argument("--high-threshold", type=float, default=0.02)
    parser.add_argument("--idw-power", type=float, default=1.2)
    parser.add_argument("--rbf-length-scale", type=float, default=36.0)
    parser.add_argument("--rbf-ridge", type=float, default=1e-3)
    parser.add_argument("--gpr-length-scale", type=float, default=36.0)
    parser.add_argument("--gpr-noise", type=float, default=5e-3)
    parser.add_argument("--eps", type=float, default=1e-6)
    args = parser.parse_args()

    failures: list[str] = []
    for ratio in args.ratios:
        try:
            evaluate_ratio(ratio, args)
        except Exception as exc:
            failures.append(f"{ratio}: {exc}")
            print(f"[RATIO_FAIL] {ratio}/{args.split}: {exc}")
    if failures:
        raise SystemExit("；".join(failures))


if __name__ == "__main__":
    main()
