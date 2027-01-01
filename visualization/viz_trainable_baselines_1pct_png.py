from __future__ import annotations

import argparse
import math
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from train import activate_concentration, build_loaders, build_model, forward_model


DEFAULT_DATA_ROOT = (
    "data/avbp_structured_dataset_128_sparse_1pct.h5"
)
DEFAULT_RUNS_ROOT = "runs_avbp/extended_baselines_v2"
DEFAULT_OUTDIR = "viz_mambano_avbp/extended_baselines_v2_1pct_png"


@dataclass(frozen=True)
class TrainableVizSpec:
    title: str
    name: str
    algo: str
    embed_dim: int
    depth: int


TRAINABLE_SPECS = [
    TrainableVizSpec("PFS", "pfs", "pfs", 64, 8),
    TrainableVizSpec("UNET", "unet", "unet", 48, 8),
    TrainableVizSpec("RESNET", "resnet", "resnet", 64, 10),
    TrainableVizSpec("FNO", "fno", "fno", 64, 6),
    TrainableVizSpec("DEEPONET", "deeponet", "deeponet", 128, 8),
    TrainableVizSpec("CNO", "cno", "cno", 32, 3),
]
TRAINABLE_SPEC_BY_NAME = {spec.name: spec for spec in TRAINABLE_SPECS}


FONT_5X7 = {
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01111", "10000", "10000", "10000", "10000", "10000", "01111"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01111", "10000", "10000", "10011", "10001", "10001", "01111"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["11111", "00100", "00100", "00100", "00100", "00100", "11111"],
    "J": ["00111", "00010", "00010", "00010", "10010", "10010", "01100"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "Q": ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10001", "10101", "10101", "10101", "01010"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    "Z": ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "10000", "11110", "00001", "00001", "11110"],
    "6": ["01110", "10000", "10000", "11110", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00001", "01110"],
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
}


def parse_time_indices(text: str) -> list[int]:
    return [int(value.strip()) for value in text.split(",") if value.strip()]


def next_sample(loader, sample_index: int):
    for index, batch in enumerate(loader):
        if index == sample_index:
            return batch
    raise IndexError(f"sample-index={sample_index} 超出验证集长度。")


def trainable_ckpt_path(runs_root: Path, spec: TrainableVizSpec) -> Path:
    return runs_root / "trainable" / "1pct" / spec.name / "checkpoints" / f"best_{spec.name}_1pct.pth"


def load_checkpoint_arch(ckpt_path: Path) -> dict:
    blob = torch.load(str(ckpt_path), map_location="cpu")
    if isinstance(blob, dict) and isinstance(blob.get("arch"), dict):
        return dict(blob["arch"])
    return {}


def load_state(model: torch.nn.Module, ckpt_path: Path, device: torch.device) -> None:
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"checkpoint 不存在: {ckpt_path}")
    blob = torch.load(str(ckpt_path), map_location=device)
    state_dict = blob.get("state_dict", blob) if isinstance(blob, dict) else blob
    cleaned = {
        key.replace("module.", "", 1) if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }
    result = model.load_state_dict(cleaned, strict=True)
    missing = list(getattr(result, "missing_keys", []))
    unexpected = list(getattr(result, "unexpected_keys", []))
    print(f"[Load] {ckpt_path.name}: missing={len(missing)}, unexpected={len(unexpected)}")


def build_trainable_model(
    spec: TrainableVizSpec,
    device: torch.device,
    grid_size: int,
    max_sensors: int,
    ckpt_path: Path,
) -> torch.nn.Module:
    arch = {
        "embed_dim": spec.embed_dim,
        "depth": spec.depth,
        "obs_val_in_dim": 3,
        "max_sensors": max_sensors,
        "mambano_backbone": "modified",
    }
    arch.update(load_checkpoint_arch(ckpt_path))
    arch["max_sensors"] = max_sensors
    model = build_model(spec.algo, in_ch=4, out_ch=1, grid_size=grid_size, arch=arch, device=device)
    model.eval()
    return model


def finite_values(arrays: list[np.ndarray]) -> list[float]:
    values: list[float] = []
    for arr in arrays:
        for value in np.asarray(arr, dtype=np.float64).reshape(-1).tolist():
            value = float(value)
            if math.isfinite(value):
                values.append(value)
    return values


def percentile_arrays(arrays: list[np.ndarray], percentile: float) -> float:
    values = finite_values(arrays)
    if not values:
        return 0.0
    values.sort()
    if len(values) == 1:
        return values[0]
    position = (len(values) - 1) * percentile / 100.0
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return values[lower]
    weight = position - lower
    return values[lower] * (1.0 - weight) + values[upper] * weight


def sample_rmse(pred: np.ndarray, gt: np.ndarray) -> float:
    diff = np.asarray(pred, dtype=np.float64) - np.asarray(gt, dtype=np.float64)
    if diff.size == 0:
        return float("nan")
    sq_sum = sum(float(value) for value in (diff * diff).reshape(-1).tolist())
    return math.sqrt(sq_sum / diff.size)


def sample_active_rmse(pred: np.ndarray, gt: np.ndarray, threshold: float) -> float:
    pred_list = np.asarray(pred, dtype=np.float64).tolist()
    gt_list = np.asarray(gt, dtype=np.float64).tolist()
    sq_sum = 0.0
    count = 0
    for t_idx, frame in enumerate(gt_list):
        for y_idx, row in enumerate(frame):
            for x_idx, gt_value in enumerate(row):
                if float(gt_value) > threshold:
                    diff = float(pred_list[t_idx][y_idx][x_idx]) - float(gt_value)
                    sq_sum += diff * diff
                    count += 1
    return math.sqrt(sq_sum / count) if count else float("nan")


def print_prediction_diagnostics(preds: dict[str, np.ndarray], gt: np.ndarray, active_threshold: float) -> None:
    print("[Diagnostics] current sample prediction ranges")
    for name, pred in preds.items():
        values = finite_values([pred])
        pred_min = min(values) if values else float("nan")
        pred_max = max(values) if values else float("nan")
        pred_mean = sum(values) / len(values) if values else float("nan")
        print(
            f"[Diagnostics] {name:10s} "
            f"min={pred_min:.5g} max={pred_max:.5g} mean={pred_mean:.5g} "
            f"RMSE={sample_rmse(pred, gt):.5g} ActiveRMSE={sample_active_rmse(pred, gt, active_threshold):.5g}"
        )


def write_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(image, dtype=np.uint8)
    height, width, channels = arr.shape
    if channels != 3:
        raise ValueError("PNG writer expects RGB image.")

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw_rows = []
    for row in arr.tolist():
        raw_rows.append(b"\x00" + bytes([channel for pixel in row for channel in pixel]))
    payload = b"".join(raw_rows)
    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(payload, level=6))
    png += chunk(b"IEND", b"")
    path.write_bytes(png)


def draw_text(canvas: np.ndarray, x: int, y: int, text: str, color: tuple[int, int, int] = (0, 0, 0), scale: int = 2) -> None:
    cursor = x
    for char in text.upper():
        pattern = FONT_5X7.get(char, FONT_5X7[" "])
        for py, row in enumerate(pattern):
            for px, bit in enumerate(row):
                if bit == "1":
                    y0 = y + py * scale
                    x0 = cursor + px * scale
                    canvas[y0 : y0 + scale, x0 : x0 + scale] = color
        cursor += 6 * scale


def draw_centered_text(canvas: np.ndarray, x: int, y: int, width: int, text: str, scale: int = 2) -> None:
    text_width = len(text) * 6 * scale
    draw_text(canvas, x + max(0, (width - text_width) // 2), y, text, scale=scale)


def color_turbo(v: float) -> tuple[int, int, int]:
    stops = [
        (0.00, (48, 18, 59)),
        (0.15, (44, 91, 221)),
        (0.35, (31, 184, 199)),
        (0.55, (65, 235, 97)),
        (0.75, (247, 218, 55)),
        (0.90, (243, 109, 30)),
        (1.00, (126, 3, 2)),
    ]
    return interpolate_color(v, stops)


def color_inferno(v: float) -> tuple[int, int, int]:
    stops = [
        (0.00, (0, 0, 0)),
        (0.20, (45, 12, 83)),
        (0.45, (134, 36, 96)),
        (0.70, (229, 92, 45)),
        (0.90, (252, 209, 75)),
        (1.00, (255, 255, 190)),
    ]
    return interpolate_color(v, stops)


def interpolate_color(v: float, stops: list[tuple[float, tuple[int, int, int]]]) -> tuple[int, int, int]:
    value = min(1.0, max(0.0, float(v)))
    for idx in range(len(stops) - 1):
        left_v, left_c = stops[idx]
        right_v, right_c = stops[idx + 1]
        if value <= right_v:
            alpha = (value - left_v) / max(right_v - left_v, 1e-12)
            return tuple(int(left_c[channel] * (1.0 - alpha) + right_c[channel] * alpha) for channel in range(3))
    return stops[-1][1]


def resize_nearest(field: np.ndarray, size: int) -> list[list[float]]:
    arr = np.asarray(field, dtype=np.float32)
    height, width = arr.shape
    values = arr.tolist()
    resized: list[list[float]] = []
    for y in range(size):
        src_y = min(height - 1, int(y * height / size))
        row: list[float] = []
        for x in range(size):
            src_x = min(width - 1, int(x * width / size))
            row.append(float(values[src_y][src_x]))
        resized.append(row)
    return resized


def field_to_rgb(field: np.ndarray, vmax: float, cmap: str, size: int) -> np.ndarray:
    resized = resize_nearest(field, size)
    image = np.zeros((size, size, 3), dtype=np.uint8)
    for y, row in enumerate(resized):
        for x, value in enumerate(row):
            norm = 0.0 if vmax <= 0 else float(value) / vmax
            color = color_inferno(norm) if cmap == "inferno" else color_turbo(norm)
            image[y, x] = color
    return image


def draw_sensors(panel: np.ndarray, obs_pos_px: np.ndarray, obs_mask: np.ndarray, crop: tuple[slice, slice] | None) -> None:
    points = np.asarray(obs_pos_px, dtype=np.float32).tolist()
    masks = np.asarray(obs_mask, dtype=bool).tolist()
    panel_size = panel.shape[0]
    if crop is None:
        x0, y0 = 0, 0
        width = 128
        height = 128
    else:
        sy, sx = crop
        x0 = sx.start or 0
        y0 = sy.start or 0
        width = max(1, (sx.stop or 128) - x0)
        height = max(1, (sy.stop or 128) - y0)
    for point, keep in zip(points, masks):
        if not keep:
            continue
        px = float(point[0])
        py = float(point[1])
        if px < x0 or py < y0 or px >= x0 + width or py >= y0 + height:
            continue
        x = int((px - x0) / width * panel_size)
        y = int((py - y0) / height * panel_size)
        for yy in range(max(0, y - 1), min(panel_size, y + 2)):
            for xx in range(max(0, x - 1), min(panel_size, x + 2)):
                panel[yy, xx] = (255, 255, 255)


def make_zoom(gt: np.ndarray, threshold: float, pad: int) -> tuple[slice, slice]:
    gt_list = np.asarray(gt, dtype=np.float32).tolist()
    ys: list[int] = []
    xs: list[int] = []
    for frame in gt_list:
        for y, row in enumerate(frame):
            for x, value in enumerate(row):
                if float(value) > threshold:
                    ys.append(y)
                    xs.append(x)
    if not ys:
        return slice(0, gt.shape[-2]), slice(0, gt.shape[-1])
    return (
        slice(max(0, min(ys) - pad), min(gt.shape[-2], max(ys) + pad + 1)),
        slice(max(0, min(xs) - pad), min(gt.shape[-1], max(xs) + pad + 1)),
    )


def paste_panel(canvas: np.ndarray, panel: np.ndarray, x: int, y: int, title: str) -> None:
    title_h = 24
    h, w, _ = panel.shape
    canvas[y : y + title_h + h, x : x + w] = 255
    draw_centered_text(canvas, x, y + 5, w, title, scale=2)
    canvas[y + title_h : y + title_h + h, x : x + w] = panel


def plot_time_png(
    gt: np.ndarray,
    preds: dict[str, np.ndarray],
    obs_pos_px: np.ndarray,
    obs_mask: np.ndarray,
    time_index: int,
    out_path: Path,
    pairs_per_row: int,
    crop: tuple[slice, slice] | None,
    active_threshold: float,
) -> None:
    names = list(preds.keys())
    if crop is None:
        gt_frame = gt[time_index]
        pred_frames = {name: pred[time_index] for name, pred in preds.items()}
    else:
        sy, sx = crop
        gt_frame = gt[time_index, sy, sx]
        pred_frames = {name: pred[time_index, sy, sx] for name, pred in preds.items()}

    conc_vmax = max(percentile_arrays([gt_frame], 99.7), 1e-8)
    err_frames = {name: np.abs(pred - gt_frame) for name, pred in pred_frames.items()}
    err_vmax = max(percentile_arrays(list(err_frames.values()), 99.0), 1e-8)

    panel_size = 150 if crop is None else 170
    title_h = 24
    gap = 8
    groups = [names[idx : idx + pairs_per_row] for idx in range(0, len(names), pairs_per_row)]
    cols = 1 + pairs_per_row * 2
    rows = len(groups)
    width = cols * panel_size + (cols + 1) * gap
    height = rows * (panel_size + title_h) + (rows + 1) * gap + 30
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    draw_centered_text(canvas, 0, 8, width, f"TRAINABLE 1PCT T{time_index}", scale=2)

    for row_idx, group in enumerate(groups):
        y = 30 + gap + row_idx * (panel_size + title_h + gap)
        x = gap
        gt_panel = field_to_rgb(gt_frame, conc_vmax, "turbo", panel_size)
        paste_panel(canvas, gt_panel, x, y, "GT")
        x += panel_size + gap
        for name in group:
            pred_panel = field_to_rgb(pred_frames[name], conc_vmax, "turbo", panel_size)
            draw_sensors(pred_panel, obs_pos_px, obs_mask, crop)
            paste_panel(canvas, pred_panel, x, y, f"{name} PRED")
            x += panel_size + gap
            err_panel = field_to_rgb(err_frames[name], err_vmax, "inferno", panel_size)
            paste_panel(canvas, err_panel, x, y, f"{name} ERR")
            x += panel_size + gap

    write_png(out_path, canvas)
    print(f"[Saved] {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    parser.add_argument("--runs-root", default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--outdir", default=DEFAULT_OUTDIR)
    parser.add_argument("--sample-index", type=int, default=4)
    parser.add_argument("--time-indices", default="0,2,4,7")
    parser.add_argument("--grid-size", type=int, default=128)
    parser.add_argument("--training-samples", type=int, default=4048)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--c-activation", default="identity", choices=["identity", "sigmoid", "softplus"])
    parser.add_argument("--active-threshold", type=float, default=0.005)
    parser.add_argument("--zoom-pad", type=int, default=10)
    parser.add_argument("--model-pairs-per-row", type=int, default=3)
    parser.add_argument(
        "--trainable-names",
        nargs="+",
        default=[spec.name for spec in TRAINABLE_SPECS],
        choices=[spec.name for spec in TRAINABLE_SPECS],
    )
    args = parser.parse_args()

    data_root = Path(args.data_root)
    runs_root = Path(args.runs_root)
    outdir = Path(args.outdir)
    if not data_root.is_file():
        raise FileNotFoundError(f"数据文件不存在: {data_root}")
    if not runs_root.is_dir():
        raise FileNotFoundError(f"结果目录不存在: {runs_root}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")
    print(f"[Data] {data_root}")
    print(f"[Runs] {runs_root}")

    _, val_loader, _ = build_loaders(
        batch_size=1,
        training_samples=args.training_samples,
        grid_size=args.grid_size,
        data_root=str(data_root),
        num_workers=args.num_workers,
        stride=args.stride,
        seq_len=args.seq_len,
    )
    batch = next_sample(val_loader, args.sample_index)
    max_sensors = int(batch[2].shape[2])

    preds: dict[str, np.ndarray] = {}
    gt_np: np.ndarray | None = None
    obs_pos_px: np.ndarray | None = None
    obs_mask_np: np.ndarray | None = None

    with torch.no_grad():
        for name in args.trainable_names:
            spec = TRAINABLE_SPEC_BY_NAME[name]
            ckpt = trainable_ckpt_path(runs_root, spec)
            model = build_trainable_model(spec, device, args.grid_size, max_sensors, ckpt)
            load_state(model, ckpt, device=device)
            pred_c, _pred_src, _src_is_logit, target, obs_bundle, *_ = forward_model(
                model,
                batch,
                device,
                need_obs_dim=3,
            )
            pred_c = torch.clamp(activate_concentration(pred_c, args.c_activation), 0.0, 1.0)
            preds[spec.title] = np.asarray(pred_c.detach().cpu().tolist(), dtype=np.float32)[0, :, 0]
            if gt_np is None:
                gt_np = np.asarray(target.detach().cpu().tolist(), dtype=np.float32)[0, :, 0]
                obs_pos_norm, _obs_val, obs_mask = obs_bundle
                obs_pos_px = np.asarray(obs_pos_norm.detach().cpu().tolist(), dtype=np.float32)[0]
                obs_pos_px[:, 0] *= args.grid_size - 1
                obs_pos_px[:, 1] *= args.grid_size - 1
                obs_mask_np = np.asarray(obs_mask.detach().cpu().tolist(), dtype=bool)[0]
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    assert gt_np is not None
    assert obs_pos_px is not None
    assert obs_mask_np is not None
    print_prediction_diagnostics(preds, gt_np, args.active_threshold)

    time_indices = [idx for idx in parse_time_indices(args.time_indices) if idx < gt_np.shape[0]]
    zoom = make_zoom(gt_np, args.active_threshold, args.zoom_pad)
    for time_index in time_indices:
        plot_time_png(
            gt_np,
            preds,
            obs_pos_px,
            obs_mask_np,
            time_index,
            outdir / f"sample_{args.sample_index:03d}_t{time_index:02d}_trainable_full.png",
            args.model_pairs_per_row,
            None,
            args.active_threshold,
        )
        plot_time_png(
            gt_np,
            preds,
            obs_pos_px,
            obs_mask_np,
            time_index,
            outdir / f"sample_{args.sample_index:03d}_t{time_index:02d}_trainable_zoom.png",
            args.model_pairs_per_row,
            zoom,
            args.active_threshold,
        )
    print(f"[Done] saved to {outdir.resolve()}")


if __name__ == "__main__":
    main()
