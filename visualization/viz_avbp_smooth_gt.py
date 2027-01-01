import argparse
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def sample_key(index: int) -> str:
    return f"Sample_{index:05d}"


def list_sample_indices(h5_file: h5py.File) -> list[int]:
    indices = []
    for key in h5_file.keys():
        if not key.startswith("Sample_"):
            continue
        try:
            indices.append(int(key.split("_", 1)[1]))
        except ValueError:
            continue
    return sorted(indices)


def read_concentration(h5_file: h5py.File, index: int) -> tuple[np.ndarray, dict]:
    key = sample_key(index)
    if key not in h5_file:
        raise KeyError(f"missing group: {key}")
    group = h5_file[key]
    concentration = group["full_concentration"][:].astype(np.float32)
    attrs = dict(group.attrs)
    return concentration, attrs


def get_extent(h5_file: h5py.File, fallback_grid_size: int) -> list[float]:
    bbox = h5_file.attrs.get("bounding_box", None)
    if bbox is not None and len(bbox) == 4:
        x_min, x_max, y_min, y_max = [float(v) for v in bbox]
        return [x_min, x_max, y_min, y_max]
    return [0.0, float(fallback_grid_size - 1), 0.0, float(fallback_grid_size - 1)]


def print_h5_info(h5_file: h5py.File, path: Path, sample_indices: list[int]) -> None:
    print(f"[File] {path}")
    print(f"[Samples] {len(sample_indices)}")
    print("[Root attrs]")
    for key in sorted(h5_file.attrs.keys()):
        print(f"  {key}: {h5_file.attrs[key]}")


def compute_vmax(
    h5_file: h5py.File,
    sample_indices: list[int],
    time_indices: list[int],
    percentile: float,
    manual_vmax: float | None,
) -> float:
    if manual_vmax is not None:
        return max(float(manual_vmax), 1e-8)

    values = []
    for sample_index in sample_indices:
        concentration, _attrs = read_concentration(h5_file, sample_index)
        valid_times = [t for t in time_indices if 0 <= t < concentration.shape[0]]
        if not valid_times:
            continue
        values.append(concentration[valid_times].reshape(-1))

    if not values:
        return 1.0
    all_values = np.concatenate(values)
    positive = all_values[all_values > 0]
    if positive.size == 0:
        return max(float(np.max(all_values)), 1e-8)
    return max(float(np.percentile(positive, percentile)), 1e-8)


def plot_overview(
    h5_file: h5py.File,
    outdir: Path,
    sample_indices: list[int],
    time_indices: list[int],
    extent: list[float],
    vmax: float,
    interpolation: str,
) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    n_rows = len(sample_indices)
    n_cols = len(time_indices)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(3.0 * n_cols, 2.8 * n_rows),
        constrained_layout=True,
    )
    if n_rows == 1:
        axes = axes[None, :]
    if n_cols == 1:
        axes = axes[:, None]

    last_im = None
    for row, sample_index in enumerate(sample_indices):
        concentration, attrs = read_concentration(h5_file, sample_index)
        frame_start = int(attrs.get("frame_start", -1))
        frame_end = int(attrs.get("frame_end", -1))
        for col, time_index in enumerate(time_indices):
            ax = axes[row, col]
            if 0 <= time_index < concentration.shape[0]:
                field = concentration[time_index]
                last_im = ax.imshow(
                    field,
                    origin="lower",
                    extent=extent,
                    cmap="turbo",
                    vmin=0.0,
                    vmax=vmax,
                    interpolation=interpolation,
                    aspect="auto",
                )
                ax.text(
                    0.02,
                    0.96,
                    f"max={field.max():.4g}",
                    transform=ax.transAxes,
                    ha="left",
                    va="top",
                    fontsize=8,
                    color="white",
                    bbox=dict(facecolor="black", alpha=0.35, edgecolor="none"),
                )
            else:
                ax.axis("off")
                continue

            if row == 0:
                ax.set_title(f"t={time_index}")
            if col == 0:
                ax.set_ylabel(f"sample={sample_index}\nframes={frame_start}-{frame_end}")
            ax.set_xlabel("x")

    if last_im is not None:
        fig.colorbar(last_im, ax=axes, shrink=0.86, label="Concentration")

    output = outdir / "smooth_gt_overview.png"
    fig.suptitle("AVBP smooth ground truth overview")
    fig.savefig(output, dpi=220)
    plt.close(fig)
    print(f"[Saved] {output}")


def plot_each_sample(
    h5_file: h5py.File,
    outdir: Path,
    sample_indices: list[int],
    time_indices: list[int],
    extent: list[float],
    vmax: float,
    interpolation: str,
) -> None:
    detail_dir = outdir / "samples"
    detail_dir.mkdir(parents=True, exist_ok=True)

    for sample_index in sample_indices:
        concentration, attrs = read_concentration(h5_file, sample_index)
        valid_times = [t for t in time_indices if 0 <= t < concentration.shape[0]]
        if not valid_times:
            continue

        fig, axes = plt.subplots(
            1,
            len(valid_times),
            figsize=(3.2 * len(valid_times), 3.0),
            constrained_layout=True,
        )
        if len(valid_times) == 1:
            axes = [axes]

        last_im = None
        for ax, time_index in zip(axes, valid_times):
            field = concentration[time_index]
            last_im = ax.imshow(
                field,
                origin="lower",
                extent=extent,
                cmap="turbo",
                vmin=0.0,
                vmax=vmax,
                interpolation=interpolation,
                aspect="auto",
            )
            ax.set_title(f"t={time_index} | max={field.max():.4g}")
            ax.set_xlabel("x")
            ax.set_ylabel("y")

        if last_im is not None:
            fig.colorbar(last_im, ax=axes, shrink=0.85, label="Concentration")

        frame_start = int(attrs.get("frame_start", -1))
        frame_end = int(attrs.get("frame_end", -1))
        fig.suptitle(f"Sample_{sample_index:05d} | frames={frame_start}-{frame_end}")
        output = detail_dir / f"sample_{sample_index:05d}.png"
        fig.savefig(output, dpi=220)
        plt.close(fig)
        print(f"[Saved] {output}")


def choose_default_samples(all_indices: list[int], requested: list[int] | None) -> list[int]:
    if requested:
        return [idx for idx in requested if idx in set(all_indices)]
    if not all_indices:
        return []
    positions = np.linspace(0, len(all_indices) - 1, num=min(6, len(all_indices)))
    return [all_indices[int(round(pos))] for pos in positions]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=str,
        default="data/avbp_structured_dataset_128_smooth_sigma1p0.h5",
    )
    parser.add_argument("--outdir", type=str, default="viz_avbp_smooth_gt")
    parser.add_argument("--sample-indices", type=int, nargs="*", default=None)
    parser.add_argument("--time-indices", type=int, nargs="+", default=[0, 2, 4, 7])
    parser.add_argument("--vmax-percentile", type=float, default=99.5)
    parser.add_argument("--manual-vmax", type=float, default=None)
    parser.add_argument("--interpolation", type=str, default="bilinear", choices=["nearest", "bilinear"])
    args = parser.parse_args()

    h5_path = Path(args.data_root)
    if not h5_path.exists():
        raise FileNotFoundError(f"missing H5 file: {h5_path}")

    outdir = Path(args.outdir)
    with h5py.File(h5_path, "r") as h5_file:
        all_indices = list_sample_indices(h5_file)
        print_h5_info(h5_file, h5_path, all_indices)
        sample_indices = choose_default_samples(all_indices, args.sample_indices)
        if not sample_indices:
            raise RuntimeError("No valid sample indices selected.")

        first_concentration, _attrs = read_concentration(h5_file, sample_indices[0])
        grid_size = int(first_concentration.shape[-1])
        extent = get_extent(h5_file, grid_size)
        vmax = compute_vmax(
            h5_file=h5_file,
            sample_indices=sample_indices,
            time_indices=args.time_indices,
            percentile=args.vmax_percentile,
            manual_vmax=args.manual_vmax,
        )
        print(f"[Plot] samples={sample_indices}")
        print(f"[Plot] times={args.time_indices}")
        print(f"[Plot] vmax={vmax:.6g}")

        plot_overview(
            h5_file=h5_file,
            outdir=outdir,
            sample_indices=sample_indices,
            time_indices=args.time_indices,
            extent=extent,
            vmax=vmax,
            interpolation=args.interpolation,
        )
        plot_each_sample(
            h5_file=h5_file,
            outdir=outdir,
            sample_indices=sample_indices,
            time_indices=args.time_indices,
            extent=extent,
            vmax=vmax,
            interpolation=args.interpolation,
        )

    print(f"[Done] output dir: {outdir.resolve()}")


if __name__ == "__main__":
    main()
