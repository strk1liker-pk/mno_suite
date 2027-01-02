from __future__ import annotations

import argparse
import csv
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np

from datasets.splits import sample_keys
from visualization._inputs import check_outputs, input_file


def selected_window_keys(h5_file: h5py.File, mask_id: int, run_id: str | None = None) -> list[str]:
    """Require one sensor layout and one run for a continuous sequence."""
    runs = set()
    by_start: dict[int, str] = {}
    available_masks: set[int] = set()
    for key in sample_keys(h5_file).values():
        group = h5_file[key]
        run = group.attrs.get("les_run_id", "")
        if isinstance(run, bytes):
            run = run.decode("utf-8")
        if run_id is not None and str(run) != run_id:
            continue
        if "full_concentration" not in group:
            raise KeyError(f"{key}: missing full_concentration")
        if "mask_id" not in group.attrs or "frame_start" not in group.attrs:
            raise KeyError(f"{key}: need mask_id and frame_start; use --sample-id for a single record")
        current_mask = int(group.attrs["mask_id"])
        available_masks.add(current_mask)
        if current_mask != mask_id:
            continue
        runs.add(str(run))
        if len(runs) > 1:
            raise ValueError("Multiple runs; specify --run-id or --sample-id")
        start = int(group.attrs["frame_start"])
        if start in by_start:
            raise RuntimeError(
                f"Duplicate window for mask={mask_id} and frame_start={start}: "
                f"{by_start[start]} and {key}."
            )
        by_start[start] = key
    if not by_start:
        raise ValueError(
            f"No records for mask_id={mask_id}, run_id={run_id}; available masks={sorted(available_masks)}."
        )
    return [by_start[start] for start in sorted(by_start)]


def recover_continuous_ground_truth(
    data_root: Path,
    mask_id: int,
    run_id: str | None = None,
) -> tuple[np.ndarray, dict[str, object]]:
    """Reassemble stride-one windows, verifying every overlapping frame."""
    with h5py.File(data_root, "r") as h5_file:
        keys = selected_window_keys(h5_file, mask_id, run_id)
        if "seq_len" not in h5_file.attrs or "window_stride" not in h5_file.attrs:
            raise KeyError("Need seq_len and window_stride attributes to assemble multiple windows")
        expected_seq_len = int(h5_file.attrs["seq_len"])
        expected_stride = int(h5_file.attrs["window_stride"])
        if expected_seq_len <= 0:
            raise ValueError(f"Invalid seq_len={expected_seq_len}.")
        if expected_stride != 1:
            raise ValueError(
                f"Expected window_stride=1, got {expected_stride}."
            )
        starts = [int(h5_file[key].attrs["frame_start"]) for key in keys]
        if starts[0] != 0:
            raise ValueError(f"Expected start frame 0, got {starts[0]}")
        if len(starts) > 1 and not np.all(np.diff(starts) == expected_stride):
            raise ValueError(
                "Non-contiguous frame_start values."
            )
        first = h5_file[keys[0]]
        first_field = np.asarray(first["full_concentration"], dtype=np.float32)
        if first_field.ndim != 3:
            raise ValueError(
                f"Expected full_concentration [T,H,W], got {first_field.shape}."
            )
        height, width = first_field.shape[-2:]
        total_frames = 0
        for key in keys:
            group = h5_file[key]
            if "frame_end" not in group.attrs:
                raise KeyError(f"{key}: missing frame_end")
            start = int(group.attrs["frame_start"])
            steps = int(group["full_concentration"].shape[0])
            frame_end = int(group.attrs["frame_end"])
            if steps != expected_seq_len:
                raise ValueError(
                    f"{key}: expected {expected_seq_len} frames, got {steps}."
                )
            if frame_end != start + steps - 1:
                raise ValueError(
                    f"{key}: frame_end={frame_end} inconsistent with window length."
                )
            total_frames = max(total_frames, start + steps)

        field_sum = np.zeros((total_frames, height, width), dtype=np.float64)
        field_count = np.zeros((total_frames, 1, 1), dtype=np.float64)
        for window_index, key in enumerate(keys, start=1):
            group = h5_file[key]
            start = int(group.attrs["frame_start"])
            field = np.asarray(group["full_concentration"], dtype=np.float32)
            if field.shape[1:] != (height, width):
                raise ValueError(
                    f"{key}: expected grid {(height, width)}, got {field.shape[1:]}."
                )
            if not np.all(np.isfinite(field)):
                raise ValueError(f"{key}: nonfinite full_concentration")
            if float(np.min(field)) < -1.0e-7:
                raise ValueError(
                    f"{key}: negative concentration, min={float(np.min(field)):.6g}."
                )
            end = start + field.shape[0]
            existing = field_count[start:end, 0, 0] > 0.0
            if np.any(existing):
                previous = field_sum[start:end][existing] / field_count[start:end][existing]
                if not np.allclose(previous, field[existing], rtol=1.0e-5, atol=1.0e-7):
                    raise ValueError(
                        f"{key}: inconsistent target values for overlapping frames."
                    )
            field_sum[start:end] += field
            field_count[start:end] += 1.0
            if window_index == 1 or window_index % 50 == 0 or window_index == len(keys):
                print(
                    f"[Recover] windows={window_index}/{len(keys)} "
                    f"frame_start={start}",
                    flush=True,
                )

        missing = np.flatnonzero(field_count[:, 0, 0] == 0.0)
        if missing.size:
            raise RuntimeError(f"Missing frames: {missing.tolist()}")
        sequence = (field_sum / field_count).astype(np.float32)
        if not np.all(np.isfinite(sequence)):
            raise ValueError("Nonfinite reconstructed sequence")
        attrs = {str(key): h5_file.attrs[key] for key in h5_file.attrs}
    return sequence, attrs


def parse_frame_indices(text: str, total_frames: int) -> list[int] | None:
    if text.strip().lower() == "auto":
        return None
    indices = [int(value.strip()) for value in text.split(",") if value.strip()]
    if not indices:
        raise ValueError("frame-indices cannot be empty")
    if indices != sorted(set(indices)):
        raise ValueError("Frame indices must be strictly increasing")
    invalid = [value for value in indices if value < 0 or value >= total_frames]
    if invalid:
        raise IndexError(f"Indices outside [0,{total_frames - 1}]: {invalid}")
    return indices


def evenly_spaced_indices(total_frames: int, count: int) -> list[int]:
    return np.rint(np.linspace(0, total_frames - 1, count)).astype(int).tolist()


def select_frames_by_cumulative_change(sequence: np.ndarray, count: int) -> list[int]:
    """Sample at equal intervals of cumulative field change."""
    total_frames = int(sequence.shape[0])
    if count < 2:
        raise ValueError("num-frames must be at least 2.")
    if count > total_frames:
        raise ValueError(f"num-frames={count} exceeds available frames {total_frames}.")

    differences = np.sqrt(
        np.mean(np.diff(sequence.astype(np.float64), axis=0) ** 2, axis=(1, 2))
    )
    cumulative = np.concatenate([[0.0], np.cumsum(differences)])
    if not np.isfinite(cumulative[-1]) or cumulative[-1] <= 1.0e-12:
        return evenly_spaced_indices(total_frames, count)

    targets = np.linspace(0.0, cumulative[-1], count)
    selected: list[int] = []
    for target_index, target in enumerate(targets):
        candidate = int(np.searchsorted(cumulative, target, side="left"))
        lower = 0 if not selected else selected[-1] + 1
        remaining = count - target_index - 1
        upper = total_frames - remaining - 1
        selected.append(min(upper, max(lower, candidate)))
    selected[0] = 0
    selected[-1] = total_frames - 1
    return selected


def select_frames_by_expanding_area(
    sequence: np.ndarray,
    count: int,
    active_threshold: float,
) -> list[int]:
    """Sample stages of increasing active plume area."""
    total_frames = int(sequence.shape[0])
    if count < 2:
        raise ValueError("num-frames must be at least 2.")
    if count > total_frames:
        raise ValueError(f"num-frames={count} exceeds available frames {total_frames}.")

    active_area = np.sum(sequence > active_threshold, axis=(1, 2), dtype=np.int64)
    running_max = np.maximum.accumulate(active_area)
    record_indices = [0]
    record_indices.extend(
        int(index)
        for index in np.flatnonzero(active_area[1:] > running_max[:-1]) + 1
    )
    record_indices = sorted(set(record_indices))
    if len(record_indices) < count:
        return select_frames_by_cumulative_change(sequence, count)

    positions = np.rint(np.linspace(0, len(record_indices) - 1, count)).astype(int)
    selected = [record_indices[int(position)] for position in positions]
    if len(set(selected)) != count:
        return select_frames_by_cumulative_change(sequence, count)
    return selected


def active_evolution_bounds(
    sequence: np.ndarray,
    minimum_mass_fraction: float,
) -> tuple[int, int]:
    """Find the temporal extent of plume activity."""
    mass = np.sum(np.maximum(sequence, 0.0), axis=(1, 2), dtype=np.float64)
    peak = float(np.max(mass)) if mass.size else 0.0
    if peak <= 1.0e-12:
        return 0, sequence.shape[0] - 1
    active = np.flatnonzero(mass >= peak * minimum_mass_fraction)
    if active.size == 0:
        return 0, sequence.shape[0] - 1
    return int(active[0]), int(active[-1])


def robust_vmax(sequence: np.ndarray, percentile: float) -> float:
    finite = sequence[np.isfinite(sequence)]
    positive = finite[finite > 0.0]
    if positive.size == 0:
        return 1.0
    return max(float(np.percentile(positive, percentile)), 1.0e-8)


def save_frame_summary(
    sequence: np.ndarray,
    frame_indices: list[int],
    active_threshold: float,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "order",
                "frame_index",
                "maximum",
                "mean",
                "total_mass",
                "active_area_fraction",
            ],
        )
        writer.writeheader()
        for order, frame_index in enumerate(frame_indices, start=1):
            field = sequence[frame_index]
            writer.writerow(
                {
                    "order": order,
                    "frame_index": frame_index,
                    "maximum": f"{float(np.max(field)):.9g}",
                    "mean": f"{float(np.mean(field)):.9g}",
                    "total_mass": f"{float(np.sum(field)):.9g}",
                    "active_area_fraction": f"{float(np.mean(field > active_threshold)):.9g}",
                }
            )


def plot_ground_truth_evolution(
    sequence: np.ndarray,
    frame_indices: list[int],
    output_stem: Path,
    panels_per_row: int,
    cmap: str,
    interpolation: str,
    vmax_percentile: float,
    dpi: int,
    show_frame_labels: bool,
    display_gamma: float,
    output_format: str,
) -> None:
    if panels_per_row <= 0:
        raise ValueError("panels-per-row must be greater than 0.")
    columns = min(panels_per_row, len(frame_indices))
    rows = (len(frame_indices) + columns - 1) // columns
    vmax = robust_vmax(sequence, vmax_percentile)

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(2.25 * columns + 0.45, 2.25 * rows),
        squeeze=False,
        constrained_layout=True,
    )
    used_axes: list[plt.Axes] = []
    image = None
    for panel_index, frame_index in enumerate(frame_indices):
        row, column = divmod(panel_index, columns)
        axis = axes[row, column]
        used_axes.append(axis)
        image = axis.imshow(
            sequence[frame_index],
            origin="lower",
            cmap=cmap,
            norm=PowerNorm(gamma=display_gamma, vmin=0.0, vmax=vmax),
            interpolation=interpolation,
        )
        if show_frame_labels:
            axis.set_title(f"Frame {frame_index}", fontsize=10, fontweight="bold", pad=5)
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_color("#D5DAE0")
            spine.set_linewidth(0.7)

    for panel_index in range(len(frame_indices), rows * columns):
        row, column = divmod(panel_index, columns)
        axes[row, column].axis("off")

    if image is not None:
        ticks = np.linspace(0.0, vmax, 5)
        colorbar = fig.colorbar(
            image,
            ax=used_axes,
            ticks=ticks,
            fraction=0.025,
            pad=0.02,
            aspect=max(20, 10 * rows),
        )
        colorbar.set_label("Concentration", fontsize=10, fontweight="bold")
        colorbar.ax.tick_params(labelsize=8, width=0.7)
        colorbar.outline.set_linewidth(0.7)

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    if output_format in {"png", "both"}:
        png_path = output_stem.with_suffix(".png")
        check_outputs(png_path)
        fig.savefig(png_path, dpi=dpi, bbox_inches="tight", facecolor="white")
        saved_paths.append(png_path)
    if output_format in {"pdf", "both"}:
        pdf_path = output_stem.with_suffix(".pdf")
        check_outputs(pdf_path)
        fig.savefig(pdf_path, dpi=dpi, bbox_inches="tight", facecolor="white")
        saved_paths.append(pdf_path)
    plt.close(fig)
    print(f"[Scale] shared concentration range: 0 to {vmax:.6g}", flush=True)
    for saved_path in saved_paths:
        print(f"[Saved] {saved_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize the continuous ground-truth gas concentration evolution."
    )
    parser.add_argument("--data-root", default="data/sample_1pct.h5")
    parser.add_argument("--outdir", default="runs/visualization/evolution")
    parser.add_argument("--filename", default="ground_truth_evolution")
    parser.add_argument("--audit-csv", action="store_true", help="Save statistics of the selected target fields.")
    parser.add_argument("--sample-id", type=int, help="Plot just one record, using local frame indices.")
    parser.add_argument("--mask-id", type=int)
    parser.add_argument("--run-id", help="Select one LES run when assembling adjacent windows.")
    parser.add_argument(
        "--frame-indices",
        default="auto",
        help="Comma-separated frame indices, or auto.",
    )
    parser.add_argument("--num-frames", type=int, default=5)
    parser.add_argument("--panels-per-row", type=int, default=5)
    parser.add_argument(
        "--auto-min-mass-fraction",
        type=float,
        default=0.01,
        help="Start at the first frame reaching this fraction of the maximum total concentration.",
    )
    parser.add_argument("--active-threshold", type=float, default=0.005)
    parser.add_argument(
        "--auto-selection",
        choices=["expansion", "change"],
        default="expansion",
        help="Select by increasing active area or cumulative field change.",
    )
    parser.add_argument(
        "--auto-area-threshold",
        type=float,
        default=0.0005,
        help="Threshold for the active plume area.",
    )
    parser.add_argument("--vmax-percentile", type=float, default=99.5)
    parser.add_argument(
        "--display-gamma",
        type=float,
        default=0.35,
        help="Power-law display mapping shared by all panels.",
    )
    parser.add_argument("--cmap", default="viridis")
    parser.add_argument("--interpolation", choices=["nearest", "bilinear"], default="bilinear")
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument(
        "--output-format",
        choices=["pdf", "png", "both"],
        default="pdf",
        help="Figure output format. The default writes only the PDF file.",
    )
    parser.add_argument(
        "--show-frame-labels",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    args = parser.parse_args()

    data_root = input_file(args.data_root)
    if not args.filename or Path(args.filename).name != args.filename or args.filename in (".", ".."):
        parser.error("--filename must be a file stem, not a path")
    if args.sample_id is not None and (args.mask_id is not None or args.run_id is not None):
        parser.error("Select either a single record or windows from one run and layout")
    if args.mask_id is not None and args.mask_id < 0:
        parser.error("--mask-id must be nonnegative")
    if args.active_threshold < 0.0:
        raise ValueError("active-threshold must be at least 0.")
    if args.auto_area_threshold < 0.0:
        raise ValueError("auto-area-threshold must be at least 0.")
    if not 0.0 <= args.auto_min_mass_fraction < 1.0:
        raise ValueError("auto-min-mass-fraction must be in [0,1).")
    if not 0.0 < args.vmax_percentile <= 100.0:
        raise ValueError("vmax-percentile must be in (0,100].")
    if args.display_gamma <= 0.0:
        raise ValueError("display-gamma must be greater than 0.")
    if args.dpi <= 0:
        raise ValueError("dpi must be greater than 0.")

    print(f"[Data] {data_root}", flush=True)
    if args.sample_id is None:
        sequence, attrs = recover_continuous_ground_truth(data_root, args.mask_id or 0, args.run_id)
    else:
        with h5py.File(data_root, "r") as reader:
            keys = sample_keys(reader)
            if args.sample_id not in keys:
                raise ValueError(f"No sample with id {args.sample_id}")
            sequence = np.asarray(reader[keys[args.sample_id]]["full_concentration"], dtype=np.float32)
            if sequence.ndim != 3 or not sequence.size or not np.isfinite(sequence).all():
                raise ValueError("Expected finite full_concentration [T,H,W]")
            attrs = {"seq_len": len(sequence)}
    print(
        f"[Sequence] frames={sequence.shape[0]} grid={sequence.shape[1]}x{sequence.shape[2]} "
        f"seq_len={attrs.get('seq_len', 'unknown')} "
        f"window_stride={attrs.get('window_stride', 'unknown')}",
        flush=True,
    )
    frame_indices = parse_frame_indices(args.frame_indices, sequence.shape[0])
    if frame_indices is None:
        active_start, active_end = active_evolution_bounds(
            sequence,
            args.auto_min_mass_fraction,
        )
        if active_end - active_start + 1 < args.num_frames:
            active_start, active_end = 0, sequence.shape[0] - 1
        active_sequence = sequence[active_start : active_end + 1]
        if args.auto_selection == "expansion":
            local_indices = select_frames_by_expanding_area(
                active_sequence,
                args.num_frames,
                args.auto_area_threshold,
            )
        else:
            local_indices = select_frames_by_cumulative_change(
                active_sequence,
                args.num_frames,
            )
        frame_indices = [active_start + value for value in local_indices]
        print(
            f"[Auto Range] active frames={active_start}..{active_end} "
            f"minimum_mass_fraction={args.auto_min_mass_fraction:g} "
            f"selection={args.auto_selection} "
            f"area_threshold={args.auto_area_threshold:g}",
            flush=True,
        )
    print(f"[Frames] {frame_indices}", flush=True)

    outdir = Path(args.outdir).expanduser()
    output_stem = outdir / args.filename
    plot_ground_truth_evolution(
        sequence=sequence,
        frame_indices=frame_indices,
        output_stem=output_stem,
        panels_per_row=args.panels_per_row,
        cmap=args.cmap,
        interpolation=args.interpolation,
        vmax_percentile=args.vmax_percentile,
        dpi=args.dpi,
        show_frame_labels=args.show_frame_labels,
        display_gamma=args.display_gamma,
        output_format=args.output_format,
    )
    if args.audit_csv:
        summary_path = outdir / f"{args.filename}_frames.csv"
        save_frame_summary(sequence, frame_indices, args.active_threshold, summary_path)
        print(f"[Saved] {summary_path}", flush=True)


if __name__ == "__main__":
    main()
