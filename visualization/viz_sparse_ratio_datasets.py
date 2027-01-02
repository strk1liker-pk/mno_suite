import argparse
import math
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from datasets.paths import add_data_options, sample_path
from datasets.splits import sample_keys
from visualization._inputs import check_outputs, frame_indices, input_file


def load_sample(path: Path, sample_idx: int):
    with h5py.File(input_file(path), "r") as f:
        keys = sample_keys(f)
        if sample_idx not in keys:
            raise KeyError(f"{path}: no sample with id {sample_idx}")
        key = keys[sample_idx]
        for name in ("full_concentration", "sparse_coords", "sparse_values"):
            if name not in f[key]:
                raise ValueError(f"{path}: missing {key}/{name}")
        g = f[key]
        gt = g["full_concentration"][:].astype(np.float32)
        coords = g["sparse_coords"][:]
        values = g["sparse_values"][:].astype(np.float32)
        attrs = dict(f.attrs)

    if gt.ndim != 3 or not gt.size or coords.ndim != 2 or coords.shape[1] != 2 or not coords.size:
        raise ValueError(f"{path}:{key}: expected fields [T,H,W] and pixel coordinates [N,2]")
    if values.shape != (len(gt), len(coords), 1):
        raise ValueError(f"{path}:{key}: expected sparse_values [T,N,1]")
    if not all(np.isfinite(a).all() for a in (coords, gt, values)):
        raise ValueError(f"{path}:{key}: nonfinite data")
    if (coords != np.floor(coords)).any() or (coords < 0).any() or (coords >= (gt.shape[2], gt.shape[1])).any():
        raise ValueError(f"{path}:{key}: invalid pixel coordinates")
    return key, gt, coords.astype(np.intp), values, attrs


def ratio_label(path: Path, coords: np.ndarray, attrs: dict, h: int, w: int) -> str:
    ratio = coords.shape[0] / max(1, h * w) * 100.0
    attr_ratio = attrs.get("sparsity_ratio_percent", None)
    if attr_ratio is not None:
        ratio = float(attr_ratio)
    return f"{path.stem} | N={coords.shape[0]} | {ratio:.3f}%"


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


def plot_ratio_grid(loaded, outdir: Path, sample_idx: int, time_idx: int, vmax_percentile: float):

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
    check_outputs(out)
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"[Saved] {out}")


def plot_one_file(sample, out: Path, time_indices: list[int], vmax_percentile: float):
    path, key, gt, coords, values, attrs = sample
    h, w = gt.shape[-2:]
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

    check_outputs(out)
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"[Saved] {out}")


def main():
    parser = argparse.ArgumentParser()
    add_data_options(parser)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--ratios", nargs="+", default=["1pct"])
    parser.add_argument("--grid-size", type=int, default=128)
    parser.add_argument("--outdir", type=Path, default=Path("runs/visualization/layouts"))
    parser.add_argument("--sample-idx", type=int, default=0)
    parser.add_argument("--time-indices", type=int, nargs="+", default=[0, 2, 4, 7])
    parser.add_argument("--summary-time", type=int, default=0)
    parser.add_argument("--vmax-percentile", type=float, default=99.5)
    args = parser.parse_args()

    if args.data_root is not None and len(args.ratios) != 1:
        parser.error("Use --data-dir and --data-template for multiple sampling ratios")
    files = [input_file(sample_path(args.data_dir, ratio, args.data_template,
                                    data_root=args.data_root, grid_size=args.grid_size))
             for ratio in args.ratios]
    if len({p.resolve() for p in files}) != len(files):
        parser.error("Each sampling ratio needs a distinct file")
    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    loaded = []
    outputs = []
    for index, path in enumerate(files):
        key, gt, coords, values, attrs = load_sample(path, args.sample_idx)
        frame_indices([args.summary_time, *args.time_indices], len(gt))
        if loaded and not np.array_equal(loaded[0][2], gt):
            raise ValueError(f"{path}:{key}: ground truth differs across sampling ratios")
        loaded.append((path, key, gt, coords, values, attrs))
        outputs.append(outdir / f"{index:02d}_{path.stem}_sample{args.sample_idx:05d}.png")
    check_outputs(*outputs)
    plot_ratio_grid(loaded, outdir, args.sample_idx, args.summary_time, args.vmax_percentile)
    for sample, output in zip(loaded, outputs):
        plot_one_file(sample, output, args.time_indices, args.vmax_percentile)


if __name__ == "__main__":
    main()
