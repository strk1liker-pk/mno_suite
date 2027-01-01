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


DEFAULT_DATA_ROOT = (
    "data/"
    "avbp_structured_dataset_128_sparse_1pct.h5"
)
DEFAULT_OUTDIR = "viz_mambano_avbp/ground_truth_evolution_1pct"


def sample_keys(h5_file: h5py.File) -> list[str]:
    keys = [key for key in h5_file.keys() if key.lower().startswith("sample_")]
    if not keys:
        raise RuntimeError("H5 中没有找到 Sample_* 数据组。")
    return sorted(keys)


def selected_window_keys(h5_file: h5py.File, mask_id: int) -> list[str]:
    """每个 frame_start 只保留指定传感器布局的一份完整真值窗口。"""
    by_start: dict[int, str] = {}
    available_masks: set[int] = set()
    for key in sample_keys(h5_file):
        group = h5_file[key]
        if "full_concentration" not in group:
            continue
        if "mask_id" not in group.attrs or "frame_start" not in group.attrs:
            raise KeyError(f"{key} 缺少必要属性 mask_id 或 frame_start。")
        current_mask = int(group.attrs["mask_id"])
        available_masks.add(current_mask)
        if current_mask != mask_id:
            continue
        start = int(group.attrs["frame_start"])
        if start in by_start:
            raise RuntimeError(
                f"mask_id={mask_id} 的 frame_start={start} 存在重复窗口: "
                f"{by_start[start]} 与 {key}。"
            )
        by_start[start] = key
    if not by_start:
        raise ValueError(
            f"mask_id={mask_id} 没有可用窗口；数据中可用 mask_id={sorted(available_masks)}。"
        )
    return [by_start[start] for start in sorted(by_start)]


def recover_continuous_ground_truth(
    data_root: Path,
    mask_id: int,
) -> tuple[np.ndarray, dict[str, object]]:
    """从步长为 1 的重叠窗口恢复按绝对时间排列的完整浓度场。"""
    with h5py.File(data_root, "r") as h5_file:
        keys = selected_window_keys(h5_file, mask_id)
        if "seq_len" not in h5_file.attrs or "window_stride" not in h5_file.attrs:
            raise KeyError("H5 根属性缺少 seq_len 或 window_stride，不能可靠恢复时间序列。")
        expected_seq_len = int(h5_file.attrs["seq_len"])
        expected_stride = int(h5_file.attrs["window_stride"])
        if expected_seq_len <= 0:
            raise ValueError(f"非法 seq_len={expected_seq_len}。")
        if expected_stride != 1:
            raise ValueError(
                f"当前脚本要求 window_stride=1，实际为 {expected_stride}。"
            )
        starts = [int(h5_file[key].attrs["frame_start"]) for key in keys]
        if starts[0] != 0:
            raise ValueError(f"连续序列必须从 frame_start=0 开始，实际为 {starts[0]}。")
        if len(starts) > 1 and not np.all(np.diff(starts) == expected_stride):
            raise ValueError(
                "frame_start 不连续，无法按声明的 window_stride 恢复真实时间轴。"
            )
        first = h5_file[keys[0]]
        first_field = np.asarray(first["full_concentration"], dtype=np.float32)
        if first_field.ndim != 3:
            raise ValueError(
                "full_concentration 应为 [T,H,W]，"
                f"实际形状为 {first_field.shape}。"
            )
        height, width = first_field.shape[-2:]
        total_frames = 0
        for key in keys:
            group = h5_file[key]
            if "frame_end" not in group.attrs:
                raise KeyError(f"{key} 缺少必要属性 frame_end。")
            start = int(group.attrs["frame_start"])
            steps = int(group["full_concentration"].shape[0])
            frame_end = int(group.attrs["frame_end"])
            if steps != expected_seq_len:
                raise ValueError(
                    f"{key} 窗口长度为 {steps}，与根属性 seq_len={expected_seq_len} 不一致。"
                )
            if frame_end != start + steps - 1:
                raise ValueError(
                    f"{key} 的 frame_end={frame_end} 与 frame_start+长度不一致。"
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
                    f"{key} 网格尺寸 {field.shape[1:]} 与首个窗口 {(height, width)} 不一致。"
                )
            if not np.all(np.isfinite(field)):
                raise ValueError(f"{key}/full_concentration 含 NaN 或 Inf。")
            if float(np.min(field)) < -1.0e-7:
                raise ValueError(
                    f"{key}/full_concentration 含明显负浓度，最小值={float(np.min(field)):.6g}。"
                )
            end = start + field.shape[0]
            existing = field_count[start:end, 0, 0] > 0.0
            if np.any(existing):
                previous = field_sum[start:end][existing] / field_count[start:end][existing]
                if not np.allclose(previous, field[existing], rtol=1.0e-5, atol=1.0e-7):
                    raise ValueError(
                        f"{key} 与前一窗口的重叠真值不一致，拒绝平均不一致数据。"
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
            raise RuntimeError(f"恢复后的连续序列缺少帧: {missing.tolist()}")
        sequence = (field_sum / field_count).astype(np.float32)
        if not np.all(np.isfinite(sequence)):
            raise ValueError("恢复后的真值序列含 NaN 或 Inf。")
        attrs = {str(key): h5_file.attrs[key] for key in h5_file.attrs}
    return sequence, attrs


def parse_frame_indices(text: str, total_frames: int) -> list[int] | None:
    if text.strip().lower() == "auto":
        return None
    indices = [int(value.strip()) for value in text.split(",") if value.strip()]
    if not indices:
        raise ValueError("frame-indices 不能为空。")
    if indices != sorted(set(indices)):
        raise ValueError("frame-indices 必须严格递增且不能重复。")
    invalid = [value for value in indices if value < 0 or value >= total_frames]
    if invalid:
        raise IndexError(f"超出有效帧范围 [0,{total_frames - 1}]: {invalid}")
    return indices


def evenly_spaced_indices(total_frames: int, count: int) -> list[int]:
    return np.rint(np.linspace(0, total_frames - 1, count)).astype(int).tolist()


def select_frames_by_cumulative_change(sequence: np.ndarray, count: int) -> list[int]:
    """沿真实序列的累计场变化等距取样，避免只展示变化很小的相邻帧。"""
    total_frames = int(sequence.shape[0])
    if count < 2:
        raise ValueError("num-frames 必须大于等于 2。")
    if count > total_frames:
        raise ValueError(f"num-frames={count} 超过总帧数 {total_frames}。")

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
    """从真实序列中选择活跃面积持续创新高的帧，突出羽流扩张过程。"""
    total_frames = int(sequence.shape[0])
    if count < 2:
        raise ValueError("num-frames 必须大于等于 2。")
    if count > total_frames:
        raise ValueError(f"num-frames={count} 超过总帧数 {total_frames}。")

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
    """定位有气体扩散活动的连续时间范围，避免自动图从全空白帧开始。"""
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
    with output_path.open("w", encoding="utf-8", newline="") as file:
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
        raise ValueError("panels-per-row 必须大于 0。")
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
        fig.savefig(png_path, dpi=dpi, bbox_inches="tight", facecolor="white")
        saved_paths.append(png_path)
    if output_format in {"pdf", "both"}:
        pdf_path = output_stem.with_suffix(".pdf")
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
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    parser.add_argument("--outdir", default=DEFAULT_OUTDIR)
    parser.add_argument("--filename", default="ground_truth_evolution_1pct")
    parser.add_argument("--mask-id", type=int, default=0)
    parser.add_argument(
        "--frame-indices",
        default="auto",
        help="逗号分隔的绝对帧编号；auto 按指定自动策略选择。",
    )
    parser.add_argument("--num-frames", type=int, default=5)
    parser.add_argument("--panels-per-row", type=int, default=5)
    parser.add_argument(
        "--auto-min-mass-fraction",
        type=float,
        default=0.01,
        help="auto 模式从总浓度达到峰值该比例的首帧开始选取。",
    )
    parser.add_argument("--active-threshold", type=float, default=0.005)
    parser.add_argument(
        "--auto-selection",
        choices=["expansion", "change"],
        default="expansion",
        help="expansion 优先选择羽流活跃面积逐步扩大的帧；change 按累计场变化选帧。",
    )
    parser.add_argument(
        "--auto-area-threshold",
        type=float,
        default=0.0005,
        help="expansion 自动选帧时判定羽流活跃区域的浓度阈值。",
    )
    parser.add_argument("--vmax-percentile", type=float, default=99.5)
    parser.add_argument(
        "--display-gamma",
        type=float,
        default=0.35,
        help="统一色标的幂次映射；小于 1 可增强低浓度羽流可见度。",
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

    data_root = Path(args.data_root).expanduser()
    if not data_root.is_file():
        raise FileNotFoundError(f"数据文件不存在: {data_root}")
    if args.mask_id < 0:
        raise ValueError("mask-id 必须大于等于 0。")
    if args.active_threshold < 0.0:
        raise ValueError("active-threshold 必须大于等于 0。")
    if args.auto_area_threshold < 0.0:
        raise ValueError("auto-area-threshold 必须大于等于 0。")
    if not 0.0 <= args.auto_min_mass_fraction < 1.0:
        raise ValueError("auto-min-mass-fraction 必须位于 [0,1)。")
    if not 0.0 < args.vmax_percentile <= 100.0:
        raise ValueError("vmax-percentile 必须位于 (0,100]。")
    if args.display_gamma <= 0.0:
        raise ValueError("display-gamma 必须大于 0。")
    if args.dpi <= 0:
        raise ValueError("dpi 必须大于 0。")

    print(f"[Data] {data_root}", flush=True)
    sequence, attrs = recover_continuous_ground_truth(data_root, args.mask_id)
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
    summary_path = outdir / f"{args.filename}_frames.csv"
    save_frame_summary(sequence, frame_indices, args.active_threshold, summary_path)
    print(f"[Saved] {summary_path}", flush=True)


if __name__ == "__main__":
    main()
