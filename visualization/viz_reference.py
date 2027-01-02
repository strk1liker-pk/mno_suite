import argparse
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from datasets.splits import sample_keys
from visualization._inputs import check_outputs, frame_indices, input_file


def read_concentration(h5_file: h5py.File, index: int) -> tuple[np.ndarray, dict]:
    key = sample_keys(h5_file)[index]
    group = h5_file[key]
    concentration = group["full_concentration"][:].astype(np.float32)
    if concentration.ndim != 3 or not concentration.size or not np.isfinite(concentration).all():
        raise ValueError(f"{key}: expected finite full_concentration [T,H,W]")
    attrs = dict(group.attrs)
    return concentration, attrs


def get_extent(h5_file: h5py.File, shape: tuple[int, int]) -> list[float]:
    bbox = h5_file.attrs.get("bounding_box", None)
    if bbox is not None and len(bbox) == 4:
        x_min, x_max, y_min, y_max = [float(v) for v in bbox]
        return [x_min, x_max, y_min, y_max]
    height, width = shape
    return [-0.5, width - 0.5, -0.5, height - 0.5]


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
        frame_indices(time_indices, len(concentration))
        values.append(concentration[time_indices].reshape(-1))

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
        squeeze=False,
    )

    last_im = None
    for row, sample_index in enumerate(sample_indices):
        concentration, attrs = read_concentration(h5_file, sample_index)
        bounds = frame_label(attrs)
        for col, time_index in enumerate(time_indices):
            ax = axes[row, col]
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

            if row == 0:
                ax.set_title(f"t={time_index}")
            if col == 0:
                ax.set_ylabel(f"sample={sample_index}{bounds}")
            ax.set_xlabel("x")

    if last_im is not None:
        fig.colorbar(last_im, ax=axes, shrink=0.86, label="Concentration")

    output = outdir / "overview.png"
    check_outputs(output)
    fig.suptitle("Ground truth overview")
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
        valid_times = frame_indices(time_indices, len(concentration))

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

        fig.suptitle(f"Sample {sample_index}{frame_label(attrs)}")
        output = detail_dir / f"sample_{sample_index:05d}.png"
        check_outputs(output)
        fig.savefig(output, dpi=220)
        plt.close(fig)
        print(f"[Saved] {output}")


def frame_label(attrs: dict) -> str:
    if "frame_start" in attrs and "frame_end" in attrs:
        return f"\nframes={attrs['frame_start']}-{attrs['frame_end']}"
    return ""


def choose_default_samples(all_indices: list[int], requested: list[int] | None) -> list[int]:
    if requested:
        missing = set(requested) - set(all_indices)
        if missing:
            raise ValueError(f"Unknown sample IDs: {sorted(missing)}")
        return requested
    if not all_indices:
        return []
    positions = np.linspace(0, len(all_indices) - 1, num=min(6, len(all_indices)))
    return [all_indices[int(round(pos))] for pos in positions]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=str,
        default="data/sample_1pct.h5",
    )
    parser.add_argument("--outdir", type=str, default="runs/visualization/ground_truth")
    parser.add_argument("--sample-indices", type=int, nargs="*", default=None)
    parser.add_argument("--time-indices", type=int, nargs="+", default=[0, 2, 4, 7])
    parser.add_argument("--vmax-percentile", type=float, default=99.5)
    parser.add_argument("--manual-vmax", type=float, default=None)
    parser.add_argument("--interpolation", type=str, default="bilinear", choices=["nearest", "bilinear"])
    args = parser.parse_args()

    h5_path = input_file(args.data_root)

    outdir = Path(args.outdir)
    with h5py.File(h5_path, "r") as h5_file:
        keys = sample_keys(h5_file)
        all_indices = sorted(keys)
        sample_indices = choose_default_samples(all_indices, args.sample_indices)
        if not sample_indices:
            raise RuntimeError("No valid sample indices selected.")

        first_concentration, _attrs = read_concentration(h5_file, sample_indices[0])
        extent = get_extent(h5_file, first_concentration.shape[-2:])
        for index in sample_indices:
            group = h5_file[keys[index]]
            if "full_concentration" not in group or group["full_concentration"].ndim != 3:
                raise ValueError(f"{group.name}: expected full_concentration [T,H,W]")
            shape = group["full_concentration"].shape
            if shape[-2:] != first_concentration.shape[-2:]:
                raise ValueError(f"{group.name}: incompatible grid size {shape[-2:]}")
            frame_indices(args.time_indices, shape[0])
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
