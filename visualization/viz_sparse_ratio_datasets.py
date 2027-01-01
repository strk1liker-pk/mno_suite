import argparse
import math
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


RATIO_ORDER = {
    "0p5pct": 0,
    "1pct": 1,
    "2pct": 2,
    "5pct": 3,
    "10pct": 4,
    "15pct": 5,
    "20pct": 6,
}


def ratio_key(path: Path) -> int:
    name = path.stem
    for key, order in RATIO_ORDER.items():
        if f"_{key}" in name:
            return order
    return 999


def find_files(data_dir: Path) -> list[Path]:
    files = sorted(data_dir.glob("avbp_structured_dataset_128_sparse_*.h5"), key=ratio_key)
    if not files:
        raise FileNotFoundError(f"没有找到稀疏率 H5 文件: {data_dir}")
    return files


def load_sample(path: Path, sample_idx: int):
    key = f"Sample_{sample_idx:05d}"
    with h5py.File(path, "r") as f:
        if key not in f:
            keys = sorted(k for k in f.keys() if k.startswith("Sample_"))
            if not keys:
                raise RuntimeError(f"{path} 中没有 Sample_XXXXX")
            key = keys[0]

        g = f[key]
        gt = g["full_concentration"][:].astype(np.float32)
        coords = g["sparse_coords"][:].astype(np.int32)
        values = g["sparse_values"][:].astype(np.float32)
        attrs = dict(f.attrs)

    return key, gt, coords, values, attrs


def ratio_label(path: Path, coords: np.ndarray, attrs: dict, h: int, w: int) -> str:
    ratio = coords.shape[0] / max(1, h * w) * 100.0
    attr_ratio = attrs.get("sparsity_ratio_percent", None)
    if attr_ratio is not None:
        ratio = float(attr_ratio)
    return f"{path.stem.replace('avbp_structured_dataset_128_sparse_', '')} | N={coords.shape[0]} | {ratio:.3f}%"


def scatter_style(n_points: int):
    if n_points <= 200:
        return 8.0, 0.85
    if n_points <= 500:
        return 4.0, 0.70
    if n_points <= 1200:
        return 1.6, 0.55
    if n_points <= 2500:
        return 0.7, 0.42
    return 0.35, 0.32


def plot_ratio_grid(files: list[Path], outdir: Path, sample_idx: int, time_idx: int, vmax_percentile: float):
    loaded = []
    for path in files:
        key, gt, coords, values, attrs = load_sample(path, sample_idx)
        loaded.append((path, key, gt, coords, values, attrs))

    h, w = loaded[0][2].shape[-2:]
    vmax = np.percentile(loaded[0][2][time_idx], vmax_percentile)
    vmax = max(float(vmax), 1e-8)

    n = len(loaded)
    cols = 2
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(7.2, 3.2 * rows), constrained_layout=True)
    axes = np.asarray(axes).reshape(rows, cols)

    last_im = None
    for ax, (path, key, gt, coords, _values, attrs) in zip(axes.ravel(), loaded):
        im = ax.imshow(gt[time_idx], origin="lower", cmap="turbo", vmin=0.0, vmax=vmax, interpolation="nearest")
        last_im = im

        xs = coords[:, 0]
        ys = coords[:, 1]
        size, alpha = scatter_style(coords.shape[0])
        ax.scatter(xs, ys, s=size, c="white", alpha=alpha, linewidths=0)

        ax.set_title(ratio_label(path, coords, attrs, h, w), fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    for ax in axes.ravel()[len(loaded):]:
        ax.axis("off")

    fig.suptitle(f"GT with sparse sensors | {loaded[0][1]} | t={time_idx}", fontsize=12)
    fig.colorbar(last_im, ax=axes.ravel().tolist(), shrink=0.82, label="Concentration")
    out = outdir / f"sparse_ratio_grid_sample{sample_idx:05d}_t{time_idx}.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"[Saved] {out}")


def plot_one_file(path: Path, outdir: Path, sample_idx: int, time_indices: list[int], vmax_percentile: float):
    key, gt, coords, values, attrs = load_sample(path, sample_idx)
    h, w = gt.shape[-2:]
    time_indices = [t for t in time_indices if 0 <= t < gt.shape[0]]
    vmax = max(float(np.percentile(gt[time_indices], vmax_percentile)), 1e-8)

    fig, axes = plt.subplots(len(time_indices), 3, figsize=(9.2, 2.7 * len(time_indices)), constrained_layout=True)
    axes = np.asarray(axes)
    if axes.ndim == 1:
        axes = axes[None, :]

    xs = coords[:, 0]
    ys = coords[:, 1]
    size, alpha = scatter_style(coords.shape[0])

    last_gt = None
    last_sparse = None
    for row, t in enumerate(time_indices):
        ax = axes[row, 0]
        last_gt = ax.imshow(gt[t], origin="lower", cmap="turbo", vmin=0.0, vmax=vmax, interpolation="nearest")
        ax.set_title("GT" if row == 0 else "")
        ax.set_ylabel(f"t={t}")
        ax.set_xticks([])
        ax.set_yticks([])

        ax = axes[row, 1]
        ax.imshow(gt[t], origin="lower", cmap="turbo", vmin=0.0, vmax=vmax, interpolation="nearest")
        ax.scatter(xs, ys, s=size, c="white", alpha=alpha, linewidths=0)
        ax.set_title("GT + sensors" if row == 0 else "")
        ax.set_xticks([])
        ax.set_yticks([])

        sparse_map = np.full((h, w), np.nan, dtype=np.float32)
        sparse_map[ys, xs] = values[t, :, 0]
        ax = axes[row, 2]
        ax.imshow(gt[t], origin="lower", cmap="gray", alpha=0.18, interpolation="nearest")
        last_sparse = ax.imshow(sparse_map, origin="lower", cmap="turbo", vmin=0.0, vmax=vmax, interpolation="nearest")
        ax.set_title("Sparse values" if row == 0 else "")
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(ratio_label(path, coords, attrs, h, w) + f" | {key}", fontsize=12)
    fig.colorbar(last_gt, ax=axes[:, :2].ravel().tolist(), shrink=0.82, label="GT concentration")
    fig.colorbar(last_sparse, ax=axes[:, 2].ravel().tolist(), shrink=0.82, label="Sparse value")

    out = outdir / f"{path.stem}_sample{sample_idx:05d}.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"[Saved] {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="包含 avbp_structured_dataset_128_sparse_*.h5 的文件夹",
    )
    parser.add_argument("--outdir", type=str, default="viz_sparse_ratio_datasets")
    parser.add_argument("--sample-idx", type=int, default=0)
    parser.add_argument("--time-indices", type=int, nargs="+", default=[0, 2, 4, 7])
    parser.add_argument("--summary-time", type=int, default=0)
    parser.add_argument("--vmax-percentile", type=float, default=99.5)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    files = find_files(data_dir)
    print("[Files]")
    for path in files:
        print(" ", path)

    plot_ratio_grid(files, outdir, args.sample_idx, args.summary_time, args.vmax_percentile)
    for path in files:
        plot_one_file(path, outdir, args.sample_idx, args.time_indices, args.vmax_percentile)


if __name__ == "__main__":
    main()
