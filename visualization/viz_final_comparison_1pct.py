from __future__ import annotations

import argparse
import math
import os
import struct
import sys
import zlib
from dataclasses import dataclass
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch

from datasets.splits import check_partition


DEFAULT_DATA_ROOT = (
    "data/avbp_structured_dataset_128_sparse_1pct.h5"
)
DEFAULT_OURS_CKPT = "runs/lift/1pct/checkpoints/best_mambano_smooth_modified_1pct.pth"
DEFAULT_LMO_CKPT = "checkpoints/best_lmo_1pct.pth"
DEFAULT_LSTM_CKPT = "checkpoints/best_lstm_1pct.pth"
DEFAULT_PINN_CKPT = "checkpoints/best_pinn_1pct.pth"
DEFAULT_RECFNO_CKPT = "checkpoints/best_recfno_1pct.pth"
DEFAULT_DMPIGCN_CKPT = "checkpoints/best_dmpigcn_1pct.pth"
DEFAULT_DMPIGCN_REPO = "third_party/GasLeakagePIGCN_repo"
DEFAULT_DMPIGCN_OUTPUT_ROOT = (
    "third_party/GasLeakagePIGCN_repo/outputs/fan_hua_xing"
)
DEFAULT_DMPIGCN_CURRENT_FRAME_OUTPUT_ROOT = "runs/dmpigcn"
DEFAULT_DMPIGCN_CHECKPOINT_DIR = "checkpoints"
DEFAULT_EXTENDED_RUNS_ROOT = "runs_avbp/extended_baselines_v2"
EXTENT = [-20.0, 180.0, -100.0, 100.0]


@dataclass(frozen=True)
class TrainableVizSpec:
    title: str
    name: str
    algo: str
    embed_dim: int
    depth: int


@dataclass(frozen=True)
class SmoothTextSpec:
    text: str
    x: int
    y: int
    width: int
    size: int
    color: tuple[int, int, int]
    bold: bool = False


EXTENDED_TRAINABLE_SPECS = [
    TrainableVizSpec("PFS", "pfs", "pfs", 64, 8),
    TrainableVizSpec("UNet", "unet", "unet", 48, 8),
    TrainableVizSpec("ResNet", "resnet", "resnet", 64, 10),
    TrainableVizSpec("FNO", "fno", "fno", 64, 6),
    TrainableVizSpec("DeepONet", "deeponet", "deeponet", 128, 8),
    TrainableVizSpec("CNO", "cno", "cno", 32, 3),
]
EXTENDED_TRAINABLE_BY_NAME = {spec.name: spec for spec in EXTENDED_TRAINABLE_SPECS}

TRADITIONAL_METHODS = [
    ("Nearest", "nearest"),
    ("Linear", "linear"),
    ("Cubic", "cubic"),
    ("IDW", "idw"),
    ("RBF", "rbf"),
    ("GPR", "gpr"),
]

DISPLAY_NAMES = {
    "Ours": "LIFT",
    "PINN": "PINN",
    "LSTM": "LSTM",
    "UNet": "UNet",
    "PFS": "PFs",
}

TEMPORAL_GROUP_SPECS = [
    ("core", ["Ours", "DM-PIGCN", "LMO", "PINN", "RecFNO", "LSTM"]),
    ("trainable", ["Ours", "PFS", "UNet", "ResNet", "FNO", "DeepONet", "CNO"]),
    ("traditional", ["Ours", "Nearest", "Linear", "Cubic", "IDW", "RBF", "GPR"]),
]

COLOR_SCHEMES: dict[str, dict[str, Any]] = {
    "viridis": {
        "canvas": (255, 255, 255),
        "background": (68, 1, 84),
        "grid": (215, 220, 228),
        "text": (20, 25, 30),
        "sensor": (246, 248, 250),
        "stops": [
            (0.00, (68, 1, 84)),
            (0.25, (59, 82, 139)),
            (0.50, (33, 145, 140)),
            (0.75, (94, 201, 98)),
            (1.00, (253, 231, 37)),
        ],
        "error_stops": [
            (0.00, (0, 0, 4)),
            (0.20, (66, 10, 104)),
            (0.40, (147, 38, 103)),
            (0.60, (221, 81, 58)),
            (0.80, (252, 165, 10)),
            (1.00, (252, 255, 164)),
        ],
    },
    "plume": {
        "canvas": (255, 255, 255),
        "background": (5, 7, 121),
        "grid": (220, 224, 232),
        "text": (42, 50, 60),
        "sensor": (246, 248, 250),
        "stops": [
            (0.00, (5, 7, 121)),
            (0.15, (8, 35, 205)),
            (0.32, (0, 150, 255)),
            (0.48, (0, 238, 236)),
            (0.63, (84, 244, 123)),
            (0.77, (229, 246, 54)),
            (0.89, (255, 142, 22)),
            (1.00, (226, 22, 25)),
        ],
        "error_stops": [
            (0.00, (5, 7, 121)),
            (0.18, (20, 31, 166)),
            (0.38, (0, 142, 246)),
            (0.58, (0, 226, 213)),
            (0.75, (242, 235, 58)),
            (0.89, (255, 124, 25)),
            (1.00, (211, 20, 35)),
        ],
    },
    "paper": {
        "canvas": (255, 255, 255),
        "background": (247, 249, 251),
        "grid": (217, 224, 230),
        "text": (45, 55, 65),
        "sensor": (47, 59, 68),
        "stops": [
            (0.00, (215, 238, 243)),
            (0.24, (117, 199, 197)),
            (0.50, (242, 208, 107)),
            (0.75, (237, 138, 58)),
            (1.00, (201, 63, 63)),
        ],
        "error_stops": [
            (0.00, (247, 249, 251)),
            (0.24, (255, 236, 194)),
            (0.52, (246, 174, 91)),
            (0.76, (224, 91, 65)),
            (1.00, (145, 35, 48)),
        ],
    },
    "white": {
        "canvas": (255, 255, 255),
        "background": (255, 255, 255),
        "grid": (220, 226, 231),
        "text": (38, 48, 58),
        "sensor": (38, 50, 59),
        "stops": [
            (0.00, (234, 244, 248)),
            (0.22, (168, 218, 220)),
            (0.43, (69, 184, 172)),
            (0.64, (244, 211, 94)),
            (0.82, (242, 142, 43)),
            (1.00, (158, 42, 43)),
        ],
        "error_stops": [
            (0.00, (255, 255, 255)),
            (0.22, (255, 240, 205)),
            (0.48, (248, 180, 96)),
            (0.74, (221, 82, 61)),
            (1.00, (132, 31, 45)),
        ],
    },
    "muted": {
        "canvas": (255, 255, 255),
        "background": (244, 248, 250),
        "grid": (211, 220, 226),
        "text": (50, 60, 68),
        "sensor": (52, 64, 72),
        "stops": [
            (0.00, (220, 239, 243)),
            (0.24, (134, 203, 205)),
            (0.48, (88, 176, 190)),
            (0.68, (233, 196, 106)),
            (0.84, (238, 143, 87)),
            (1.00, (166, 61, 64)),
        ],
        "error_stops": [
            (0.00, (244, 248, 250)),
            (0.24, (249, 233, 202)),
            (0.50, (236, 171, 108)),
            (0.76, (205, 91, 75)),
            (1.00, (133, 48, 61)),
        ],
    },
    "cfd": {
        "canvas": (255, 255, 255),
        "background": (8, 12, 128),
        "grid": (215, 220, 228),
        "text": (35, 42, 50),
        "sensor": (238, 242, 245),
        "stops": [
            (0.00, (8, 12, 128)),
            (0.14, (0, 70, 245)),
            (0.32, (0, 205, 255)),
            (0.52, (72, 245, 142)),
            (0.70, (218, 255, 64)),
            (0.86, (255, 153, 20)),
            (1.00, (232, 24, 20)),
        ],
        "error_stops": [
            (0.00, (8, 12, 128)),
            (0.25, (58, 23, 147)),
            (0.50, (201, 55, 91)),
            (0.75, (250, 143, 32)),
            (1.00, (255, 244, 105)),
        ],
    },
}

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
    ".": ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
    "=": ["00000", "11111", "00000", "11111", "00000", "00000", "00000"],
    ":": ["00000", "01100", "01100", "00000", "01100", "01100", "00000"],
}


def parse_time_indices(text: str, seq_len: int) -> list[int]:
    if text.strip().lower() in {"auto", "uniform"}:
        if seq_len < 3:
            raise ValueError("Three-frame selection requires seq-len >= 3.")
        last = seq_len - 1
        indices = [0, seq_len // 2, last]
    else:
        indices = [int(value.strip()) for value in text.split(",") if value.strip()]
    if not indices:
        raise ValueError("time-indices must not be empty.")
    if any(index < 0 for index in indices):
        raise ValueError(f"time-indices must be non-negative: {indices}")
    if len(set(indices)) != len(indices):
        raise ValueError(f"time-indices must not contain duplicates: {indices}")
    if any(index >= seq_len for index in indices):
        raise ValueError(f"time-indices={indices} exceeds seq-len={seq_len}.")
    return sorted(indices)


def select_temporal_stage_indices(
    gt_sequence: np.ndarray,
    active_threshold: float,
) -> list[int]:
    """按真实羽流进展从序列前、中、后段各选一个展示时刻。"""
    sequence = np.asarray(gt_sequence, dtype=np.float32)
    if sequence.ndim != 3 or sequence.shape[0] < 3:
        raise ValueError(
            f"自动阶段选帧需要 [T,H,W] 且 T>=3，当前形状为 {sequence.shape}。"
        )

    frame_mass: list[float] = []
    frame_area: list[float] = []
    for frame in sequence.tolist():
        mass = 0.0
        area = 0
        for row in frame:
            for raw_value in row:
                value = float(raw_value)
                if not math.isfinite(value):
                    continue
                positive = max(0.0, value)
                mass += positive
                if positive > active_threshold:
                    area += 1
        frame_mass.append(mass)
        frame_area.append(float(area))

    peak_mass = max(frame_mass)
    peak_area = max(frame_area)
    if peak_mass <= 0.0 and peak_area <= 0.0:
        last = sequence.shape[0] - 1
        fallback = [0, sequence.shape[0] // 2, last]
        print(f"[Temporal Stages] GT 无有效羽流，使用均匀阶段索引 {fallback}（仅控制台显示）。")
        return fallback

    progress = [
        0.5 * (mass / peak_mass if peak_mass > 0.0 else 0.0)
        + 0.5 * (area / peak_area if peak_area > 0.0 else 0.0)
        for mass, area in zip(frame_mass, frame_area)
    ]
    frame_count = sequence.shape[0]
    early_stop = min(frame_count - 2, max(0, (frame_count + 2) // 3 - 1))
    late_start = max(2, (2 * frame_count) // 3)
    late_candidates = list(range(late_start, frame_count))
    late_index = max(late_candidates, key=lambda index: (progress[index], index))

    early_candidates = list(range(0, early_stop + 1))
    start_threshold = 0.05 * progress[late_index]
    active_early = [
        index for index in early_candidates if progress[index] >= start_threshold
    ]
    early_index = active_early[0] if active_early else max(
        early_candidates,
        key=lambda index: (progress[index], -index),
    )

    middle_start = max(early_index + 1, frame_count // 3)
    middle_stop = min(late_index, (2 * frame_count + 2) // 3)
    middle_candidates = list(range(middle_start, middle_stop))
    if not middle_candidates:
        raise RuntimeError(
            f"无法在 early={early_index} 与 late={late_index} 之间选择中期帧。"
        )
    middle_target = 0.5 * (progress[early_index] + progress[late_index])
    temporal_center = 0.5 * (early_index + late_index)
    middle_index = min(
        middle_candidates,
        key=lambda index: (
            abs(progress[index] - middle_target),
            abs(index - temporal_center),
        ),
    )
    selected = [early_index, middle_index, late_index]
    print(
        "[Temporal Stages] 自动选择扩散初期/中期/后期="
        f"{selected} | progress={[round(progress[index], 4) for index in selected]} "
        "（索引只打印到控制台，不写入图片）"
    )
    return selected


def tensor_to_array(value: torch.Tensor, dtype: np.dtype = np.float32) -> np.ndarray:
    return np.asarray(value.detach().cpu().tolist(), dtype=dtype)


def has_any_finite(values: np.ndarray) -> bool:
    for value in np.asarray(values, dtype=np.float64).reshape(-1).tolist():
        if np.isfinite(float(value)):
            return True
    return False


def finite_values(arrays: list[np.ndarray]) -> list[float]:
    values: list[float] = []
    for arr in arrays:
        for value in np.asarray(arr, dtype=np.float64).reshape(-1).tolist():
            value = float(value)
            if np.isfinite(value):
                values.append(value)
    return values


def percentile_arrays(arrays: list[np.ndarray], percentile: float, minimum: float = 1.0e-8) -> float:
    values = finite_values(arrays)
    if not values:
        return minimum
    values.sort()
    if len(values) == 1:
        return max(values[0], minimum)
    position = (len(values) - 1) * percentile / 100.0
    lower = int(np.floor(position))
    upper = int(np.ceil(position))
    if lower == upper:
        return max(values[lower], minimum)
    alpha = position - lower
    interp = values[lower] * (1.0 - alpha) + values[upper] * alpha
    return max(float(interp), minimum)


def interpolate_color(v: float, stops: list[tuple[float, tuple[int, int, int]]]) -> tuple[int, int, int]:
    value = min(1.0, max(0.0, float(v)))
    for idx in range(len(stops) - 1):
        left_v, left_c = stops[idx]
        right_v, right_c = stops[idx + 1]
        if value <= right_v:
            alpha = (value - left_v) / max(right_v - left_v, 1.0e-12)
            return tuple(int(left_c[i] * (1.0 - alpha) + right_c[i] * alpha) for i in range(3))
    return stops[-1][1]


def color_turbo(v: float) -> tuple[int, int, int]:
    stops = [
        (0.00, (8, 12, 128)),
        (0.14, (0, 70, 245)),
        (0.32, (0, 205, 255)),
        (0.52, (72, 245, 142)),
        (0.70, (218, 255, 64)),
        (0.86, (255, 153, 20)),
        (1.00, (232, 24, 20)),
    ]
    return interpolate_color(v, stops)


def color_inferno(v: float) -> tuple[int, int, int]:
    stops = [
        (0.00, (8, 12, 128)),
        (0.14, (0, 70, 245)),
        (0.32, (0, 205, 255)),
        (0.52, (72, 245, 142)),
        (0.70, (218, 255, 64)),
        (0.86, (255, 153, 20)),
        (1.00, (232, 24, 20)),
    ]
    return interpolate_color(v, stops)


def resize_field(field: np.ndarray, size: int, interpolation: str) -> list[list[float]]:
    arr = np.asarray(field, dtype=np.float32)
    height, width = arr.shape
    src = arr.tolist()
    resized: list[list[float]] = []
    for y in range(size):
        row: list[float] = []
        src_y = (y + 0.5) * height / size - 0.5
        y0 = max(0, min(height - 1, int(np.floor(src_y))))
        y1 = max(0, min(height - 1, y0 + 1))
        wy = src_y - y0
        for x in range(size):
            src_x = (x + 0.5) * width / size - 0.5
            x0 = max(0, min(width - 1, int(np.floor(src_x))))
            x1 = max(0, min(width - 1, x0 + 1))
            wx = src_x - x0
            if interpolation == "bilinear":
                top = float(src[y0][x0]) * (1.0 - wx) + float(src[y0][x1]) * wx
                bottom = float(src[y1][x0]) * (1.0 - wx) + float(src[y1][x1]) * wx
                row.append(top * (1.0 - wy) + bottom * wy)
            else:
                nn_y = max(0, min(height - 1, int(round(src_y))))
                nn_x = max(0, min(width - 1, int(round(src_x))))
                row.append(float(src[nn_y][nn_x]))
        resized.append(row)
    return resized


def field_to_rgb(field: np.ndarray, vmax: float, cmap: str, size: int, interpolation: str) -> np.ndarray:
    if not np.isfinite(field).all():
        raise ValueError("Nonfinite values in figure")
    resized = resize_field(field, size, interpolation)
    image = np.zeros((size, size, 3), dtype=np.uint8)
    for y, row in enumerate(resized):
        for x, value in enumerate(row):
            norm = 0.0 if vmax <= 0 else float(value) / vmax
            image[size - 1 - y, x] = color_inferno(norm) if cmap == "inferno" else color_turbo(norm)
    return image


def blend_rgb(
    foreground: tuple[int, int, int],
    background: tuple[int, int, int],
    alpha: float,
) -> tuple[int, int, int]:
    value = min(1.0, max(0.0, float(alpha)))
    return tuple(
        int(round(foreground[index] * value + background[index] * (1.0 - value)))
        for index in range(3)
    )


def color_from_scheme(
    value: float,
    scheme_name: str,
    kind: str = "concentration",
    gamma: float = 1.0,
) -> tuple[int, int, int]:
    scheme = COLOR_SCHEMES[scheme_name]
    if not math.isfinite(value):
        raise ValueError("Nonfinite value in figure")
    normalized = min(1.0, max(0.0, float(value)))
    if gamma <= 0.0:
        raise ValueError("color gamma must be positive.")
    normalized = normalized ** float(gamma)
    stops_key = "error_stops" if kind == "error" else "stops"
    color = interpolate_color(normalized, scheme[stops_key])
    if scheme_name in {"cfd", "plume", "viridis"}:
        return color
    if normalized <= 0.0:
        return scheme["background"]
    alpha = min(1.0, 0.20 + 0.95 * (normalized ** 0.65))
    return blend_rgb(color, scheme["background"], alpha)


def field_to_rgb_scheme(
    field: np.ndarray,
    vmax: float,
    scheme_name: str,
    size: int,
    interpolation: str,
    kind: str = "concentration",
    gamma: float = 1.0,
) -> np.ndarray:
    resized = resize_field(field, size, interpolation)
    background = COLOR_SCHEMES[scheme_name]["background"]
    image = np.empty((size, size, 3), dtype=np.uint8)
    image[:, :] = background
    for y, row in enumerate(resized):
        for x, value in enumerate(row):
            normalized = 0.0 if vmax <= 0 else float(value) / vmax
            image[size - 1 - y, x] = color_from_scheme(
                normalized,
                scheme_name,
                kind=kind,
                gamma=gamma,
            )
    return image


def write_png_with_smooth_text(
    path: Path,
    image: np.ndarray,
    labels: list[SmoothTextSpec],
    output_scale: int = 1,
    output_dpi: int = 600,
    save_pdf: bool = False,
) -> None:
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as exc:
        raise RuntimeError("平滑字体渲染需要 Pillow，请在当前环境安装 pillow。") from exc

    regular_candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]
    bold_candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ]

    def load_font(size: int, bold: bool):
        candidates = bold_candidates if bold else regular_candidates
        for candidate in candidates:
            if Path(candidate).is_file():
                return ImageFont.truetype(candidate, size=size)
        return ImageFont.load_default()

    if output_scale <= 0:
        raise ValueError("output_scale must be positive.")
    if output_dpi <= 0:
        raise ValueError("output_dpi must be positive.")
    output_path = path if path.suffix.lower() == ".png" else path.with_suffix(".png")
    pdf_path = output_path.with_suffix(".pdf")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pil_image = Image.fromarray(np.asarray(image, dtype=np.uint8), mode="RGB")
    if output_scale != 1:
        resampling = getattr(Image, "Resampling", Image)
        pil_image = pil_image.resize(
            (pil_image.width * output_scale, pil_image.height * output_scale),
            resample=resampling.LANCZOS,
        )
    draw = ImageDraw.Draw(pil_image)
    font_cache: dict[tuple[int, bool], Any] = {}
    for label in labels:
        scaled_size = max(1, int(round(label.size * output_scale)))
        key = (scaled_size, label.bold)
        if key not in font_cache:
            font_cache[key] = load_font(scaled_size, label.bold)
        font = font_cache[key]
        if hasattr(draw, "textbbox"):
            bounds = draw.textbbox((0, 0), label.text, font=font)
            text_width = bounds[2] - bounds[0]
        else:
            text_width = draw.textsize(label.text, font=font)[0]
        scaled_x = label.x * output_scale
        scaled_y = label.y * output_scale
        scaled_width = label.width * output_scale
        text_x = scaled_x + max(0, (scaled_width - text_width) // 2)
        draw.text((text_x, scaled_y), label.text, fill=label.color, font=font)
    pil_image.save(output_path, format="PNG", optimize=True, dpi=(output_dpi, output_dpi))
    print(f"[Saved] {output_path}")
    if save_pdf:
        pil_image.save(pdf_path, format="PDF", resolution=float(output_dpi))
        print(f"[Saved] {pdf_path}")


def mask_to_rgb(
    obs_pos: np.ndarray,
    obs_mask: np.ndarray,
    crop: tuple[slice, slice] | None,
    size: int,
) -> np.ndarray:
    panel = np.zeros((size, size, 3), dtype=np.uint8)
    draw_sensors_on_panel(panel, obs_pos, obs_mask, crop, radius=0, alpha=1.0)
    return panel


def write_png(path: Path, image: np.ndarray) -> None:
    png_path = path if path.suffix.lower() == ".png" else path.with_suffix(".png")
    png_path.parent.mkdir(parents=True, exist_ok=True)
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
    png_path.write_bytes(png)
    print(f"[Saved] {png_path}")


def draw_text(canvas: np.ndarray, x: int, y: int, text: str, color: tuple[int, int, int] = (0, 0, 0), scale: int = 1) -> None:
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


def draw_centered_text(canvas: np.ndarray, x: int, y: int, width: int, text: str, scale: int = 1) -> None:
    text_width = len(text) * 6 * scale
    draw_text(canvas, x + max(0, (width - text_width) // 2), y, text, scale=scale)


def paste_panel(canvas: np.ndarray, panel: np.ndarray, x: int, y: int, title: str, title_scale: int = 1) -> None:
    title_h = 16
    h, w, _ = panel.shape
    canvas[y : y + title_h + h, x : x + w] = 255
    draw_centered_text(canvas, x, y + 4, w, title, scale=title_scale)
    canvas[y + title_h : y + title_h + h, x : x + w] = panel


def draw_mini_colorbar(canvas: np.ndarray, x: int, y: int, height: int, cmap: str) -> None:
    width = 6
    for yy in range(height):
        ratio = 1.0 - yy / max(height - 1, 1)
        color = color_inferno(ratio) if cmap == "inferno" else color_turbo(ratio)
        canvas[y + yy, x : x + width] = color
    canvas[y : y + height, x] = 0
    canvas[y : y + height, x + width - 1] = 0
    canvas[y, x : x + width] = 0
    canvas[y + height - 1, x : x + width] = 0


def paste_panel_with_bar(
    canvas: np.ndarray,
    panel: np.ndarray,
    x: int,
    y: int,
    title: str,
    cmap: str | None,
    title_scale: int = 1,
) -> None:
    paste_panel(canvas, panel, x, y, title, title_scale=title_scale)
    if cmap is not None:
        draw_mini_colorbar(canvas, x + panel.shape[1] + 3, y + 16, panel.shape[0], cmap)


def load_state(model: torch.nn.Module, ckpt_path: str, device: torch.device, strict: bool = True,
               *, data_partition: dict | None = None) -> None:
    path = Path(ckpt_path)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint 不存在: {path}")
    blob = torch.load(str(path), map_location=device)
    if data_partition is not None:
        check_partition(blob, data_partition)
    state_dict = blob.get("state_dict", blob) if isinstance(blob, dict) else blob
    cleaned = {
        key.replace("module.", "", 1) if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }
    result = model.load_state_dict(cleaned, strict=strict)
    missing = list(getattr(result, "missing_keys", []))
    unexpected = list(getattr(result, "unexpected_keys", []))
    print(f"[Load] {path.name}: missing={len(missing)}, unexpected={len(unexpected)}")
    if strict and (missing or unexpected):
        raise RuntimeError(f"checkpoint 结构不匹配: {path}")


def normalize_ratio_token(text: str) -> str:
    token = text.strip().lower().replace("%", "").replace("pct", "").replace(".", "p")
    if token in {"0p50", "00p5"}:
        token = "0p5"
    if token.endswith("p0"):
        token = token[:-2]
    if not token:
        raise ValueError("ratio 不能为空。")
    return token


def infer_dmpigcn_run_id(checkpoint_path: Path, ratio_label: str) -> str | None:
    prefix = f"fan_hua_xing_{ratio_label}_"
    stem = checkpoint_path.stem
    if not stem.startswith(prefix):
        return None
    run_id = stem[len(prefix) :]
    if run_id.endswith("_latest") or "_ddpm_" in run_id:
        return None
    return run_id or None


def find_dmpigcn_training_config(repo_dir: Path, ratio_label: str, run_id: str) -> Path | None:
    outputs_dir = repo_dir / "outputs"
    run_dir_name = f"{ratio_label}_{run_id}"
    if not outputs_dir.is_dir():
        return None
    candidates = [
        path
        for path in outputs_dir.rglob("config_train.yaml")
        if path.parent.name == run_dir_name
        and path.parent.parent.name == ratio_label
    ]
    if not candidates:
        candidates = [
            path
            for path in outputs_dir.rglob("config_train.yaml")
            if path.parent.name == run_dir_name
        ]
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def find_dmpigcn_current_frame_checkpoint(checkpoint_dir: Path) -> Path | None:
    """查找已完整导出的 current-frame DM-PIGCN 最优权重。"""
    if not checkpoint_dir.is_dir():
        return None
    candidates = [
        path
        for path in checkpoint_dir.glob("fan_hua_xing_1pct_h0_*.pth")
        if not path.stem.endswith("_latest") and path.stat().st_size > 0
    ]
    if not candidates:
        return None
    if len(candidates) != 1:
        raise ValueError("Multiple DM-PIGCN checkpoints. Specify --dmpigcn-current-frame-ckpt.")
    return candidates[0]


def resolve_dmpigcn_config(
    repo_dir: Path,
    checkpoint_path: Path,
    config_text: str | None,
    output_root_text: str,
    ratio_text: str,
) -> Path:
    if config_text:
        config_path = Path(config_text).expanduser()
        config_path = config_path if config_path.is_absolute() else (repo_dir / config_path).resolve()
        if not config_path.is_file():
            raise FileNotFoundError(f"DM-PIGCN config 不存在: {config_path}")
        return config_path

    ratio_label = f"{normalize_ratio_token(ratio_text)}pct"
    run_id = infer_dmpigcn_run_id(checkpoint_path, ratio_label)
    if not run_id:
        raise ValueError("无法从 DM-PIGCN checkpoint 文件名推断 run id，请显式传入 --dmpigcn-config。")

    output_root = Path(output_root_text).expanduser()
    config_path = output_root / ".raw" / ratio_label / f"{ratio_label}_{run_id}" / "config_train.yaml"
    if not config_path.is_file():
        found_config = find_dmpigcn_training_config(repo_dir, ratio_label, run_id)
        if found_config is not None:
            config_path = found_config
    if not config_path.is_file():
        raise FileNotFoundError(f"DM-PIGCN config 不存在，请传入 --dmpigcn-config: {config_path}")
    return config_path


def clean_keys(state_dict: dict[str, Any]) -> dict[str, Any]:
    return {
        key.replace("module.", "", 1) if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }


def extract_dmpigcn_state_dict(checkpoint_path: Path, device: torch.device) -> dict[str, Any]:
    payload = torch.load(str(checkpoint_path), map_location=device)
    if isinstance(payload, dict) and "model_state_dict" in payload:
        return clean_keys(payload["model_state_dict"])
    if isinstance(payload, dict) and "state_dict" in payload:
        return clean_keys(payload["state_dict"])
    if isinstance(payload, dict) and "pigcn_state_dict" in payload:
        return clean_keys(payload["pigcn_state_dict"])
    if isinstance(payload, dict):
        return clean_keys(payload)
    raise TypeError(f"不支持的 DM-PIGCN checkpoint 格式: {type(payload).__name__}")


def infer_pigcn_hidden_dims(state_dict: dict[str, Any]) -> list[int]:
    dims_by_layer: dict[int, int] = {}
    for key, value in state_dict.items():
        marker = "encoder.cells."
        suffix = ".conv_z.lin_rel.bias"
        if marker not in key or not key.endswith(suffix) or not torch.is_tensor(value):
            continue
        layer_text = key.split(marker, 1)[1].split(".", 1)[0]
        if layer_text.isdigit():
            dims_by_layer[int(layer_text)] = int(value.shape[0])
    return [dims_by_layer[idx] for idx in sorted(dims_by_layer)]


def align_pigcn_config_from_checkpoint(config: Any, state_dict: dict[str, Any]) -> None:
    hidden_dims = infer_pigcn_hidden_dims(state_dict)
    if not hidden_dims:
        return
    pigcn_cfg = config.model.setdefault("pigcn", {})
    current_dims = list(pigcn_cfg.get("hidden_dims", []))
    if current_dims != hidden_dims:
        print(f"[DM-PIGCN ConfigPatch] model.pigcn.hidden_dims: {current_dims} -> {hidden_dims}")
        pigcn_cfg["hidden_dims"] = hidden_dims


def load_dmpigcn_checkpoint(model: torch.nn.Module, checkpoint_path: Path, device: torch.device) -> None:
    state_dict = extract_dmpigcn_state_dict(checkpoint_path, device)
    if any(key.startswith("pigcn_state_dict.") for key in state_dict):
        state_dict = {
            key.replace("pigcn_state_dict.", "", 1): value
            for key, value in state_dict.items()
        }
        target = getattr(model, "pigcn_model", model)
    else:
        target = (
            model
            if any(key.startswith(("pigcn_model.", "ddpm_model.")) for key in state_dict)
            else getattr(model, "pigcn_model", model)
        )
    result = target.load_state_dict(state_dict, strict=True)
    missing = list(getattr(result, "missing_keys", []))
    unexpected = list(getattr(result, "unexpected_keys", []))
    print(f"[Load] {checkpoint_path.name}: missing={len(missing)}, unexpected={len(unexpected)}")
    if missing or unexpected:
        raise RuntimeError(f"DM-PIGCN checkpoint 结构不匹配: {checkpoint_path}")


def move_graph_batch_to_device(batch: Any, device: torch.device) -> Any:
    for name in ("x", "edge_index", "edge_weight", "y", "query_points"):
        value = getattr(batch, name, None)
        if isinstance(value, torch.Tensor):
            setattr(batch, name, value.to(device))
    meta = getattr(batch, "meta", None)
    if isinstance(meta, dict):
        moved_meta: dict[str, Any] = {}
        for key, value in meta.items():
            moved_meta[key] = value.to(device) if isinstance(value, torch.Tensor) else value
        batch.meta = moved_meta
    return batch


def to_square_field(values: np.ndarray, grid_size: int) -> np.ndarray:
    flat = np.asarray(values, dtype=np.float32).reshape(-1)
    expected = int(grid_size) * int(grid_size)
    if flat.size != expected:
        raise ValueError(f"DM-PIGCN 输出点数不是 {grid_size}x{grid_size}: got {flat.size}")
    return flat.reshape(grid_size, grid_size)


@contextmanager
def isolated_dmpigcn_import(repo_dir: Path):
    """隔离导入 DM-PIGCN，避免它的 models/data 包名撞上当前项目。"""
    prefixes = ("data", "evaluation", "main", "models", "training", "utils")
    saved_path = list(sys.path)
    saved_cwd = Path.cwd()
    saved_modules = {
        name: module
        for name, module in sys.modules.items()
        if name in prefixes or any(name.startswith(f"{prefix}.") for prefix in prefixes)
    }
    for name in list(saved_modules):
        sys.modules.pop(name, None)
    sys.path.insert(0, str(repo_dir))
    os.chdir(repo_dir)
    try:
        yield
    finally:
        os.chdir(saved_cwd)
        for name in list(sys.modules):
            if name in prefixes or any(name.startswith(f"{prefix}.") for prefix in prefixes):
                sys.modules.pop(name, None)
        sys.modules.update(saved_modules)
        sys.path[:] = saved_path


def get_mno_scenario_id(loader: Any, sample_index: int) -> str:
    dataset = loader.dataset
    if not 0 <= sample_index < len(dataset.index_table):
        raise IndexError(f"sample_index={sample_index} 超出当前数据划分范围。")
    h5_index, _ = dataset.index_table[sample_index]
    return dataset.sample_keys[h5_index]


def make_output_stem(sample_index: int, scenario_id: str) -> str:
    safe = "".join(ch.lower() if ch.isalnum() else "_" for ch in scenario_id).strip("_")
    return f"sample_{sample_index:03d}_{safe}"


def iter_dmpigcn_graph_samples(dataset_bundle: dict[str, Any], split: str) -> list[Any]:
    if split not in ("valid", "test"):
        raise ValueError(f"Expected a held-out split, got {split!r}")
    return list(dataset_bundle[split]["graph_samples"])


def predict_dmpigcn_sequence(
    repo_dir: Path,
    config_path: Path,
    checkpoint_path: Path,
    data_root: Path,
    device: torch.device,
    split: str,
    scenario_id: str,
    grid_size: int,
    requested_time_indices: list[int],
    window_offset: int = 0,
) -> np.ndarray:
    config_path, checkpoint_path, data_root = config_path.resolve(), checkpoint_path.resolve(), data_root.resolve()
    with isolated_dmpigcn_import(repo_dir.resolve()):
        print(f"[DM-PIGCN] repo={repo_dir}")
        print(f"[DM-PIGCN] config={config_path}")
        print(f"[DM-PIGCN] checkpoint={checkpoint_path}")
        print(f"[DM-PIGCN] split={split} scenario={scenario_id} wanted_time_indices={requested_time_indices}")
        try:
            from main import Main
        except ModuleNotFoundError as exc:
            if exc.name == "torch_geometric":
                raise RuntimeError(
                    "DM-PIGCN 依赖缺失：当前环境没有安装 torch_geometric，所以这一路基线还不能画。"
                    "先在服务器的 mamba 环境里安装 torch_geometric，再重新运行；"
                    "如果你想先跳过它看其它模型，可加 --no-include-dmpigcn。"
                ) from exc
            raise

        print("[DM-PIGCN] Main 初始化开始")
        runner = Main(str(config_path))
        print("[DM-PIGCN] Main 初始化完成")
        runner.device = device
        runner.config.data["data_root"] = str(data_root)
        runner.dataset_loader.data_cfg["data_root"] = str(data_root)
        checkpoint_state = extract_dmpigcn_state_dict(checkpoint_path, device)
        align_pigcn_config_from_checkpoint(runner.config, checkpoint_state)

        print("[DM-PIGCN] build_system 开始")
        objects = runner.build_system()
        print("[DM-PIGCN] build_system 完成")
        model = objects["dm_pigcn_model"].to(device)
        load_dmpigcn_checkpoint(model, checkpoint_path, device)
        model.eval()

        sequence = np.full((max(requested_time_indices) + 1, grid_size, grid_size), np.nan, dtype=np.float32)
        request_to_slot = {(scenario_id, window_offset + int(t)): int(t) for t in requested_time_indices}
        found_slots: set[int] = set()

        def scan_graph_samples(scan_split: str) -> None:
            samples = iter_dmpigcn_graph_samples(objects["dataset_bundle"], scan_split)
            if not samples:
                raise ValueError(f"DM-PIGCN split={scan_split!r} 没有 graph sample。")
            print(f"[DM-PIGCN] scan_split={scan_split} graph_samples={len(samples)}，开始按 scenario_id 扫描")
            for index, raw_batch in enumerate(samples):
                meta = dict(getattr(raw_batch, "meta", {}))
                request_key = (
                    str(meta.get("scenario_id", "")),
                    int(meta.get("time_index", -1)),
                )
                output_slot = request_to_slot.get(request_key)
                if output_slot is None:
                    if index > 0 and index % 200 == 0:
                        print(
                            f"[DM-PIGCN] scan_split={scan_split} scanned={index}/{len(samples)} "
                            f"found_slots={sorted(found_slots)}"
                        )
                    continue
                if output_slot in found_slots:
                    continue
                batch = move_graph_batch_to_device(raw_batch, device)
                with torch.no_grad():
                    output = model.predict_field(batch) if hasattr(model, "predict_field") else model(batch)
                sequence[output_slot] = to_square_field(tensor_to_array(output), grid_size)
                if not np.isfinite(sequence[output_slot]).all():
                    raise ValueError(f"Nonfinite DM-PIGCN prediction at frame {output_slot}")
                found_slots.add(output_slot)
                print(
                    f"[DM-PIGCN] 命中 scenario={request_key[0]} local_time={request_key[1]} "
                    f"display_slot={output_slot} | found_slots={sorted(found_slots)}"
                )
                if len(found_slots) == len(request_to_slot):
                    break

        scan_graph_samples(split)

        missing = [value for value in requested_time_indices if value not in found_slots]
        if missing:
            print(f"[DM-PIGCN] Missing target frames: {missing}")

        print(f"[DM-PIGCN] split={split} scenario={scenario_id} found_display_slots={sorted(found_slots)}")
        return sequence


def build_one_model(algo: str, device: torch.device, grid_size: int, embed_dim: int) -> torch.nn.Module:
    from train import build_model

    arch = {
        "embed_dim": embed_dim,
        "depth": 8,
        "conv_integration": "dw_sep",
        "lno_mode": "attn",
        "obs_val_in_dim": 3,
        "mambano_backbone": "modified",
    }
    model = build_model(algo, in_ch=4, out_ch=1, grid_size=grid_size, arch=arch, device=device)
    model.eval()
    return model


def trainable_ckpt_path(runs_root: Path, spec: TrainableVizSpec) -> Path:
    return runs_root / "trainable" / "1pct" / spec.name / "checkpoints" / f"best_{spec.name}_1pct.pth"


def traditional_ckpt_path(runs_root: Path, method: str) -> Path:
    return runs_root / "traditional" / "1pct" / method / "checkpoints" / f"best_{method}_1pct.pth"


def load_checkpoint_arch(ckpt_path: Path) -> dict[str, Any]:
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"checkpoint 不存在: {ckpt_path}")
    blob = torch.load(str(ckpt_path), map_location="cpu")
    if isinstance(blob, dict) and isinstance(blob.get("arch"), dict):
        return dict(blob["arch"])
    return {}


def build_extended_trainable_model(
    spec: TrainableVizSpec,
    device: torch.device,
    grid_size: int,
    max_sensors: int,
    ckpt_path: Path,
) -> torch.nn.Module:
    from train import build_model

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


def default_traditional_args(grid_size: int) -> argparse.Namespace:
    return argparse.Namespace(
        idw_power=1.2,
        rbf_length_scale=36.0,
        rbf_ridge=1e-3,
        gpr_length_scale=36.0,
        gpr_noise=5e-3,
        eps=1e-6,
        grid_size=grid_size,
    )


def load_traditional_args(ckpt_path: Path, grid_size: int, ignore_saved_args: bool) -> argparse.Namespace:
    args = default_traditional_args(grid_size)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"传统方法 checkpoint 不存在: {ckpt_path}")
    if ignore_saved_args:
        return args
    blob = torch.load(str(ckpt_path), map_location="cpu")
    saved_args = blob.get("args", {}) if isinstance(blob, dict) else {}
    for key in vars(args):
        if key in saved_args:
            setattr(args, key, saved_args[key])
    return args


def predict_traditional_for_batch(
    batch: tuple[torch.Tensor, ...],
    runs_root: Path,
    methods: list[tuple[str, str]],
    grid_size: int,
    ignore_saved_args: bool,
) -> dict[str, np.ndarray]:
    from evaluation.eval_traditional_sparse_baselines import predict_one

    _conc_seq, obs_pos, val_seq, _wu, _wv, _src_mask, obs_mask = batch
    coords = np.asarray(obs_pos[0, obs_mask[0].bool()].detach().cpu().tolist(), dtype=np.float32)
    values = np.asarray(val_seq[0, :, obs_mask[0].bool(), 0].detach().cpu().tolist(), dtype=np.float32)
    xs, ys = np.meshgrid(np.arange(grid_size, dtype=np.float32), np.arange(grid_size, dtype=np.float32))
    grid_xy = np.stack([xs.reshape(-1), ys.reshape(-1)], axis=-1)

    preds: dict[str, np.ndarray] = {}
    for title, method in methods:
        ckpt = traditional_ckpt_path(runs_root, method)
        method_args = load_traditional_args(ckpt, grid_size, ignore_saved_args)
        frames = [
            predict_one(method, coords, values[time_idx], grid_xy, grid_size, grid_size, method_args)
            for time_idx in range(values.shape[0])
        ]
        preds[title] = np.stack(frames, axis=0)
        print(f"[Traditional] {title}: {ckpt}")
    return preds


def next_sample(loader, sample_index: int) -> tuple[torch.Tensor, ...]:
    dataset = getattr(loader, "dataset", None)
    collate_fn = getattr(loader, "collate_fn", None)
    if dataset is None or collate_fn is None:
        raise RuntimeError("当前 DataLoader 缺少 dataset 或 collate_fn。")
    if not 0 <= sample_index < len(dataset):
        raise IndexError(f"sample_index={sample_index} exceeds current loader length {len(dataset)}")
    return collate_fn([dataset[sample_index]])


def finite_percentile(values: list[np.ndarray], percentile: float, minimum: float = 1.0e-8) -> float:
    return percentile_arrays(values, percentile, minimum)


def make_zoom_slices(gt: np.ndarray, threshold: float = 0.005, pad: int = 10) -> tuple[slice, slice]:
    ys: list[int] = []
    xs: list[int] = []
    gt_list = np.asarray(gt, dtype=np.float32).tolist()
    for frame in gt_list:
        for y_idx, row in enumerate(frame):
            for x_idx, value in enumerate(row):
                if float(value) > threshold:
                    ys.append(y_idx)
                    xs.append(x_idx)
    if not ys:
        return slice(0, gt.shape[-2]), slice(0, gt.shape[-1])
    y0 = max(0, min(ys) - pad)
    y1 = min(gt.shape[-2], max(ys) + pad + 1)
    x0 = max(0, min(xs) - pad)
    x1 = min(gt.shape[-1], max(xs) + pad + 1)
    return slice(y0, y1), slice(x0, x1)


def zoom_obs_points(obs_pos: np.ndarray, obs_mask: np.ndarray, zoom: tuple[slice, slice] | None) -> tuple[np.ndarray, np.ndarray]:
    valid = obs_mask.astype(bool)
    points = obs_pos[valid].copy()
    if points.size == 0:
        return points[:, 0], points[:, 1]

    if zoom is None:
        return points[:, 0], points[:, 1]

    sy, sx = zoom
    x0 = sx.start or 0
    x1 = sx.stop
    y0 = sy.start or 0
    y1 = sy.stop
    keep = (points[:, 0] >= x0) & (points[:, 0] < x1) & (points[:, 1] >= y0) & (points[:, 1] < y1)
    points = points[keep]
    if points.size == 0:
        return points[:, 0], points[:, 1]
    points[:, 0] -= x0
    points[:, 1] -= y0
    return points[:, 0], points[:, 1]


def scatter_sensors(ax, obs_x: np.ndarray, obs_y: np.ndarray, size: float, alpha: float) -> None:
    if obs_x.size == 0:
        return
    ax.scatter(
        obs_x,
        obs_y,
        s=size,
        c="white",
        edgecolors="black",
        linewidths=0.08,
        alpha=alpha,
    )


def draw_sensors_on_panel(
    panel: np.ndarray,
    obs_pos: np.ndarray,
    obs_mask: np.ndarray,
    crop: tuple[slice, slice] | None,
    radius: int,
    alpha: float,
    color: tuple[int, int, int] = (255, 255, 255),
    source_size: int = 128,
) -> None:
    points = np.asarray(obs_pos, dtype=np.float32).tolist()
    masks = np.asarray(obs_mask, dtype=bool).tolist()
    panel_size = panel.shape[0]
    radius = max(0, int(radius))
    alpha = min(1.0, max(0.0, float(alpha)))
    if crop is None:
        x0 = 0
        y0 = 0
        width = source_size
        height = source_size
    else:
        sy, sx = crop
        x0 = sx.start or 0
        y0 = sy.start or 0
        width = max(1, (sx.stop or source_size) - x0)
        height = max(1, (sy.stop or source_size) - y0)
    for point, keep in zip(points, masks):
        if not keep:
            continue
        px = float(point[0])
        py = float(point[1])
        if px < x0 or py < y0 or px >= x0 + width or py >= y0 + height:
            continue
        x = int((px - x0) / width * panel_size)
        y = panel_size - 1 - int((py - y0) / height * panel_size)
        for yy in range(max(0, y - radius), min(panel_size, y + radius + 1)):
            for xx in range(max(0, x - radius), min(panel_size, x + radius + 1)):
                base = panel[yy, xx].astype(np.float32)
                marker = np.asarray(color, dtype=np.float32)
                panel[yy, xx] = np.asarray(base * (1.0 - alpha) + marker * alpha, dtype=np.uint8)


def observation_to_rgb(
    obs_pos: np.ndarray,
    obs_values: np.ndarray,
    obs_mask: np.ndarray,
    crop: tuple[slice, slice] | None,
    source_size: int,
    panel_size: int,
    vmax: float,
) -> np.ndarray:
    """用与预测图一致的色标，将稀疏观测绘制成单像素彩色点。"""
    background = color_turbo(0.0)
    panel = np.empty((panel_size, panel_size, 3), dtype=np.uint8)
    panel[:, :] = background
    points = np.asarray(obs_pos, dtype=np.float32).tolist()
    values = np.asarray(obs_values, dtype=np.float32).reshape(-1).tolist()
    masks = np.asarray(obs_mask, dtype=bool).reshape(-1).tolist()
    if crop is None:
        x0 = 0
        y0 = 0
        width = source_size
        height = source_size
    else:
        sy, sx = crop
        x0 = sx.start or 0
        y0 = sy.start or 0
        width = max(1, (sx.stop or source_size) - x0)
        height = max(1, (sy.stop or source_size) - y0)
    for point, value, keep in zip(points, values, masks):
        if not keep:
            continue
        px = float(point[0])
        py = float(point[1])
        if px < x0 or py < y0 or px >= x0 + width or py >= y0 + height:
            continue
        x = min(panel_size - 1, max(0, int((px - x0) / width * panel_size)))
        y = panel_size - 1 - min(panel_size - 1, max(0, int((py - y0) / height * panel_size)))
        norm = 0.0 if vmax <= 0 else max(0.0, float(value)) / vmax
        panel[y, x] = color_turbo(norm)
    return panel


def observation_to_rgb_scheme(
    obs_pos: np.ndarray,
    obs_values: np.ndarray,
    obs_mask: np.ndarray,
    crop: tuple[slice, slice] | None,
    source_size: int,
    panel_size: int,
    vmax: float,
    scheme_name: str,
    gamma: float = 1.0,
) -> np.ndarray:
    scheme = COLOR_SCHEMES[scheme_name]
    panel = np.empty((panel_size, panel_size, 3), dtype=np.uint8)
    panel[:, :] = scheme["background"]
    points = np.asarray(obs_pos, dtype=np.float32).tolist()
    values = np.asarray(obs_values, dtype=np.float32).reshape(-1).tolist()
    masks = np.asarray(obs_mask, dtype=bool).reshape(-1).tolist()
    if crop is None:
        x0 = 0
        y0 = 0
        width = source_size
        height = source_size
    else:
        sy, sx = crop
        x0 = sx.start or 0
        y0 = sy.start or 0
        width = max(1, (sx.stop or source_size) - x0)
        height = max(1, (sy.stop or source_size) - y0)
    for point, value, keep in zip(points, values, masks):
        if not keep:
            continue
        px = float(point[0])
        py = float(point[1])
        if px < x0 or py < y0 or px >= x0 + width or py >= y0 + height:
            continue
        x = min(panel_size - 1, max(0, int((px - x0) / width * panel_size)))
        y = panel_size - 1 - min(panel_size - 1, max(0, int((py - y0) / height * panel_size)))
        panel[y, x] = scheme["sensor"]
        normalized = 0.0 if vmax <= 0 else max(0.0, float(value)) / vmax
        if normalized >= 0.03:
            panel[y, x] = color_from_scheme(
                normalized,
                scheme_name,
                gamma=gamma,
            )
    return panel


def draw_shared_colorbar(
    canvas: np.ndarray,
    x: int,
    y: int,
    height: int,
    cmap: str,
    vmax: float,
    label: str,
) -> None:
    bar_width = 10
    for yy in range(height):
        ratio = 1.0 - yy / max(height - 1, 1)
        color = color_inferno(ratio) if cmap == "inferno" else color_turbo(ratio)
        canvas[y + yy, x : x + bar_width] = color
    canvas[y : y + height, x] = 0
    canvas[y : y + height, x + bar_width - 1] = 0
    canvas[y, x : x + bar_width] = 0
    canvas[y + height - 1, x : x + bar_width] = 0
    draw_text(canvas, x + 16, y, f"{vmax:.3f}", scale=1)
    draw_text(canvas, x + 16, y + height - 7, "0", scale=1)
    draw_text(canvas, x, max(0, y - 14), label, scale=1)


def temporal_groups(preds: dict[str, np.ndarray]) -> list[tuple[str, list[str]]]:
    groups: list[tuple[str, list[str]]] = []
    assigned: set[str] = set()
    for group_name, requested_names in TEMPORAL_GROUP_SPECS:
        names = [name for name in requested_names if name in preds]
        non_ours = [name for name in names if name != "Ours"]
        if non_ours:
            groups.append((group_name, names))
            assigned.update(non_ours)
    remaining = [name for name in preds if name != "Ours" and name not in assigned]
    if remaining:
        names = (["Ours"] if "Ours" in preds else []) + remaining
        groups.append(("other", names))
    return groups


def plot_temporal_grid_png(
    gt: np.ndarray,
    preds: dict[str, np.ndarray],
    obs_pos: np.ndarray,
    obs_values: np.ndarray,
    obs_mask: np.ndarray,
    time_indices: list[int],
    out_path: Path,
    zoom: tuple[slice, slice] | None,
    interpolation: str,
    panel_size: int,
    kind: str,
    include_observations: bool,
    overlay_sensors: bool,
    sensor_radius: int,
    sensor_alpha: float,
) -> None:
    if kind not in {"prediction", "error"}:
        raise ValueError(f"unknown temporal plot kind: {kind}")
    if panel_size < 64:
        raise ValueError("temporal-panel-size must be at least 64.")
    if zoom is None:
        gt_plot = gt
        preds_plot = preds
    else:
        sy, sx = zoom
        gt_plot = gt[:, sy, sx]
        preds_plot = {name: value[:, sy, sx] for name, value in preds.items()}

    conc_vmax = finite_percentile([gt_plot[time_indices]], 99.7)
    err_arrays = [
        np.abs(preds_plot[name][time_indices] - gt_plot[time_indices])
        for name in preds_plot
    ]
    err_vmax = finite_percentile(err_arrays, 99.0)

    rows: list[tuple[str, str | None]] = []
    if kind == "prediction":
        rows.append(("GT", None))
        if include_observations:
            rows.append(("Sparse Obs.", "__observations__"))
    rows.extend((DISPLAY_NAMES.get(name, name), name) for name in preds_plot)

    left_width = 104
    top_height = 0
    gap_x = 6
    gap_y = 6
    right_width = 78
    timeline_height = 0
    margin = 10
    grid_width = len(time_indices) * panel_size + max(0, len(time_indices) - 1) * gap_x
    canvas_width = margin * 2 + left_width + grid_width + right_width
    canvas_height = margin * 2 + top_height + len(rows) * panel_size + max(0, len(rows) - 1) * gap_y + timeline_height
    canvas = np.full((canvas_height, canvas_width, 3), 255, dtype=np.uint8)
    grid_x = margin + left_width
    grid_y = margin + top_height

    for row_index, (row_label, source_name) in enumerate(rows):
        y = grid_y + row_index * (panel_size + gap_y)
        draw_centered_text(canvas, margin, y + panel_size // 2 - 3, left_width - 8, row_label, scale=1)
        for col, time_index in enumerate(time_indices):
            x = grid_x + col * (panel_size + gap_x)
            if source_name is None:
                panel = field_to_rgb(gt_plot[time_index], conc_vmax, "turbo", panel_size, interpolation)
            elif source_name == "__observations__":
                panel = observation_to_rgb(
                    obs_pos,
                    obs_values[time_index],
                    obs_mask,
                    zoom,
                    source_size=gt.shape[-1],
                    panel_size=panel_size,
                    vmax=conc_vmax,
                )
            elif kind == "prediction":
                panel = field_to_rgb(
                    preds_plot[source_name][time_index],
                    conc_vmax,
                    "turbo",
                    panel_size,
                    interpolation,
                )
                if overlay_sensors:
                    draw_sensors_on_panel(panel, obs_pos, obs_mask, zoom, sensor_radius, sensor_alpha)
            else:
                panel = field_to_rgb(
                    np.abs(preds_plot[source_name][time_index] - gt_plot[time_index]),
                    err_vmax,
                    "inferno",
                    panel_size,
                    interpolation,
                )
            canvas[y : y + panel_size, x : x + panel_size] = panel
            canvas[y, x : x + panel_size] = (225, 225, 225)
            canvas[y + panel_size - 1, x : x + panel_size] = (225, 225, 225)
            canvas[y : y + panel_size, x] = (225, 225, 225)
            canvas[y : y + panel_size, x + panel_size - 1] = (225, 225, 225)

    colorbar_x = grid_x + grid_width + 20
    colorbar_y = grid_y
    colorbar_height = min(panel_size * 2, max(panel_size, len(rows) * (panel_size + gap_y) - gap_y))
    if kind == "prediction":
        draw_shared_colorbar(canvas, colorbar_x, colorbar_y, colorbar_height, "turbo", conc_vmax, "CONC")
    else:
        draw_shared_colorbar(canvas, colorbar_x, colorbar_y, colorbar_height, "inferno", err_vmax, "ABS ERROR")

    write_png(out_path, canvas)


def plot_all_models_temporal_png(
    gt: np.ndarray,
    preds: dict[str, np.ndarray],
    obs_pos: np.ndarray,
    obs_values: np.ndarray,
    obs_mask: np.ndarray,
    time_indices: list[int],
    out_path: Path,
    zoom: tuple[slice, slice] | None,
    interpolation: str,
    panel_size: int,
    models_per_row: int,
    overlay_sensors: bool,
    sensor_radius: int,
    sensor_alpha: float,
    scheme_name: str,
    output_scale: int = 1,
    output_dpi: int = 600,
    concentration_gamma: float = 0.45,
    error_gamma: float = 0.75,
) -> None:
    """将参考数据与全部模型排入统一双列时序论文图。"""
    if panel_size < 40:
        raise ValueError("all-in-one-panel-size must be at least 40.")
    if models_per_row <= 0:
        raise ValueError("temporal-models-per-row must be positive.")
    if scheme_name not in COLOR_SCHEMES:
        raise ValueError(f"unknown color scheme: {scheme_name}")
    if concentration_gamma <= 0.0 or error_gamma <= 0.0:
        raise ValueError("color gamma values must be positive.")
    if zoom is None:
        gt_plot = gt
        preds_plot = preds
    else:
        sy, sx = zoom
        gt_plot = gt[:, sy, sx]
        preds_plot = {name: value[:, sy, sx] for name, value in preds.items()}

    conc_vmax = finite_percentile([gt_plot[time_indices]], 99.7)
    err_vmax = finite_percentile(
        [np.abs(pred[time_indices] - gt_plot[time_indices]) for pred in preds_plot.values()],
        99.0,
    )

    model_names = list(preds_plot.keys())
    scheme = COLOR_SCHEMES[scheme_name]
    panel_gap = 3
    mini_bar_gap = 2
    mini_bar_width = 4
    mini_label_gap = 2
    mini_label_width = 42
    sequence_gap = 12
    block_gap = 24
    row_gap = 16
    model_header_height = 36
    margin = 14
    panel_unit_width = (
        panel_size
        + mini_bar_gap
        + mini_bar_width
        + mini_label_gap
        + mini_label_width
    )
    sequence_width = (
        len(time_indices) * panel_unit_width
        + max(0, len(time_indices) - 1) * panel_gap
    )
    block_width = sequence_width * 2 + sequence_gap
    grid_width = models_per_row * block_width + max(0, models_per_row - 1) * block_gap
    model_row_count = (len(model_names) + models_per_row - 1) // models_per_row
    model_block_height = model_header_height + panel_size
    models_start_y = margin + model_block_height + row_gap
    canvas_width = margin * 2 + grid_width
    canvas_height = (
        margin * 2
        + model_block_height
        + row_gap
        + model_row_count * model_block_height
        + max(0, model_row_count - 1) * row_gap
    )
    canvas = np.empty((canvas_height, canvas_width, 3), dtype=np.uint8)
    canvas[:, :] = scheme["canvas"]
    labels: list[SmoothTextSpec] = []

    def paste_bordered_panel(panel: np.ndarray, x: int, y: int) -> None:
        canvas[y : y + panel_size, x : x + panel_size] = panel
        border = scheme["grid"]
        canvas[y, x : x + panel_size] = border
        canvas[y + panel_size - 1, x : x + panel_size] = border
        canvas[y : y + panel_size, x] = border
        canvas[y : y + panel_size, x + panel_size - 1] = border

    def draw_local_colorbar(
        x: int,
        y: int,
        height: int,
        kind: str,
        vmax: float,
    ) -> None:
        gamma = error_gamma if kind == "error" else concentration_gamma
        for yy in range(height):
            ratio = 1.0 - yy / max(height - 1, 1)
            canvas[y + yy, x : x + mini_bar_width] = color_from_scheme(
                ratio,
                scheme_name,
                kind=kind,
                gamma=gamma,
            )
        border = scheme["grid"]
        canvas[y, x : x + mini_bar_width] = border
        canvas[y + height - 1, x : x + mini_bar_width] = border
        canvas[y : y + height, x] = border
        canvas[y : y + height, x + mini_bar_width - 1] = border
        value_x = x + mini_bar_width + mini_label_gap
        tick_color = scheme["text"]
        tick_fractions = (1.0, 0.75, 0.50, 0.25, 0.0)
        for fraction in tick_fractions:
            tick_y = y + int(round((1.0 - fraction) * max(height - 1, 1)))
            tick_x0 = x + mini_bar_width
            canvas[
                max(y, tick_y) : min(y + height, tick_y + 1),
                tick_x0 : tick_x0 + 3,
            ] = tick_color
            value = float(vmax) * fraction
            value_text = "0" if fraction == 0.0 else f"{value:.3g}"
            label_y = max(y - 1, min(y + height - 8, tick_y - 4))
            labels.append(
                SmoothTextSpec(
                    text=value_text,
                    x=value_x,
                    y=label_y,
                    width=mini_label_width,
                    size=7,
                    color=tick_color,
                    bold=True,
                )
            )

    def paste_panel_with_local_bar(
        panel: np.ndarray,
        x: int,
        y: int,
        kind: str,
        vmax: float,
    ) -> None:
        paste_bordered_panel(panel, x, y)
        draw_local_colorbar(
            x + panel_size + mini_bar_gap,
            y,
            panel_size,
            kind,
            vmax,
        )

    def add_centered_label(
        text: str,
        x: int,
        y: int,
        width: int,
        size: int,
        bold: bool = True,
    ) -> None:
        labels.append(
            SmoothTextSpec(
                text=text,
                x=x,
                y=y,
                width=width,
                size=size,
                color=scheme["text"],
                bold=bold,
            )
        )

    def draw_model_headers(block_x: int, block_y: int, name: str) -> int:
        right_x = block_x + sequence_width + sequence_gap
        add_centered_label(name, block_x, block_y, block_width, 14, bold=True)
        add_centered_label("Reconstruction", block_x, block_y + 19, sequence_width, 10)
        add_centered_label("Absolute Error", right_x, block_y + 19, sequence_width, 10)
        divider_x = block_x + sequence_width + sequence_gap // 2
        canvas[block_y + 17 : block_y + model_block_height, divider_x] = scheme["grid"]
        return block_y + model_header_height

    reference_x = max(0, (canvas_width - block_width) // 2)
    reference_y = margin
    reference_right_x = reference_x + sequence_width + sequence_gap
    add_centered_label("Reference", reference_x, reference_y, block_width, 14, bold=True)
    add_centered_label("Ground Truth", reference_x, reference_y + 19, sequence_width, 10)
    add_centered_label("Sparse Observations", reference_right_x, reference_y + 19, sequence_width, 10)
    reference_divider_x = reference_x + sequence_width + sequence_gap // 2
    canvas[
        reference_y + 17 : reference_y + model_block_height,
        reference_divider_x,
    ] = scheme["grid"]
    reference_panel_y = reference_y + model_header_height
    for time_column, time_index in enumerate(time_indices):
        gt_x = reference_x + time_column * (panel_unit_width + panel_gap)
        obs_x = reference_right_x + time_column * (panel_unit_width + panel_gap)
        gt_panel = field_to_rgb_scheme(
            gt_plot[time_index],
            conc_vmax,
            scheme_name,
            panel_size,
            interpolation,
            gamma=concentration_gamma,
        )
        obs_panel = observation_to_rgb_scheme(
            obs_pos,
            obs_values[time_index],
            obs_mask,
            zoom,
            source_size=gt.shape[-1],
            panel_size=panel_size,
            vmax=conc_vmax,
            scheme_name=scheme_name,
            gamma=concentration_gamma,
        )
        paste_panel_with_local_bar(
            gt_panel,
            gt_x,
            reference_panel_y,
            "concentration",
            conc_vmax,
        )
        paste_panel_with_local_bar(
            obs_panel,
            obs_x,
            reference_panel_y,
            "concentration",
            conc_vmax,
        )

    for model_index, model_name in enumerate(model_names):
        row = model_index // models_per_row
        column = model_index % models_per_row
        block_x = margin + column * (block_width + block_gap)
        block_y = models_start_y + row * (model_block_height + row_gap)
        panel_y = draw_model_headers(block_x, block_y, DISPLAY_NAMES.get(model_name, model_name))
        error_x = block_x + sequence_width + sequence_gap
        for time_column, time_index in enumerate(time_indices):
            pred_x = block_x + time_column * (panel_unit_width + panel_gap)
            err_x = error_x + time_column * (panel_unit_width + panel_gap)
            pred_panel = field_to_rgb_scheme(
                preds_plot[model_name][time_index],
                conc_vmax,
                scheme_name,
                panel_size,
                interpolation,
                gamma=concentration_gamma,
            )
            if overlay_sensors:
                draw_sensors_on_panel(
                    pred_panel,
                    obs_pos,
                    obs_mask,
                    zoom,
                    sensor_radius,
                    sensor_alpha,
                    color=scheme["sensor"],
                    source_size=gt.shape[-1],
                )
            error_panel = field_to_rgb_scheme(
                np.abs(preds_plot[model_name][time_index] - gt_plot[time_index]),
                err_vmax,
                scheme_name,
                panel_size,
                interpolation,
                kind="error",
                gamma=error_gamma,
            )
            paste_panel_with_local_bar(
                pred_panel,
                pred_x,
                panel_y,
                "concentration",
                conc_vmax,
            )
            paste_panel_with_local_bar(
                error_panel,
                err_x,
                panel_y,
                "error",
                err_vmax,
            )

    write_png_with_smooth_text(
        out_path,
        canvas,
        labels,
        output_scale=output_scale,
        output_dpi=output_dpi,
        save_pdf=True,
    )


def plot_comparison_png(
    gt: np.ndarray,
    preds: dict[str, np.ndarray],
    obs_pos: np.ndarray,
    obs_mask: np.ndarray,
    time_indices: list[int],
    out_path: Path,
    zoom: tuple[slice, slice] | None,
    show_sensors: bool,
    sensor_radius: int,
    sensor_alpha: float,
    sensor_panels: str,
    interpolation: str,
    model_pairs_per_row: int,
) -> None:
    model_names = list(preds.keys())
    if model_pairs_per_row <= 0:
        raise ValueError("model_pairs_per_row must be positive.")
    if zoom is None:
        gt_plot = gt
        preds_plot = preds
        panel_size = 92
    else:
        sy, sx = zoom
        gt_plot = gt[:, sy, sx]
        preds_plot = {name: value[:, sy, sx] for name, value in preds.items()}
        panel_size = 108

    conc_vmax = finite_percentile([gt_plot[time_indices]], 99.7)
    err_values = [np.abs(preds_plot[name][time_indices] - gt_plot[time_indices]) for name in model_names]
    err_vmax = finite_percentile(err_values, 99.0)

    title_h = 16
    gap = 6
    pair_gap = 12
    bar_w = 9
    pair_w = panel_size * 2 + bar_w * 2 + gap * 3
    pairs_per_row = int(model_pairs_per_row)
    rows_per_time = (1 + len(model_names) + pairs_per_row - 1) // pairs_per_row
    n_rows = len(time_indices) * rows_per_time
    grid_w = pairs_per_row * pair_w + (pairs_per_row + 1) * pair_gap
    grid_h = n_rows * (panel_size + title_h) + (n_rows + 1) * gap
    canvas_w = grid_w + 10
    canvas_h = grid_h + 10
    canvas = np.full((canvas_h, canvas_w, 3), 255, dtype=np.uint8)

    row_idx = 0
    for time_index in time_indices:
        panel_pairs: list[tuple[str, np.ndarray, str | None, str, np.ndarray, str | None]] = [
            (
                "GT",
                field_to_rgb(gt_plot[time_index], conc_vmax, "turbo", panel_size, interpolation),
                "turbo",
                "OBS MASK",
                mask_to_rgb(obs_pos, obs_mask, zoom, panel_size),
                None,
            )
        ]
        for name in model_names:
            pred_panel = field_to_rgb(preds_plot[name][time_index], conc_vmax, "turbo", panel_size, interpolation)
            if show_sensors and sensor_panels in {"all", "pred"}:
                draw_sensors_on_panel(pred_panel, obs_pos, obs_mask, zoom, sensor_radius, sensor_alpha)
            err_panel = field_to_rgb(
                np.abs(preds_plot[name][time_index] - gt_plot[time_index]),
                err_vmax,
                "inferno",
                panel_size,
                interpolation,
            )
            panel_pairs.append((f"{name} PRED", pred_panel, "turbo", f"{name} ERR", err_panel, "inferno"))

        for start in range(0, len(panel_pairs), pairs_per_row):
            group = panel_pairs[start : start + pairs_per_row]
            y = gap + row_idx * (panel_size + title_h + gap)
            x = pair_gap
            for left_title, left_panel, left_cmap, right_title, right_panel, right_cmap in group:
                paste_panel_with_bar(canvas, left_panel, x, y, left_title, left_cmap, title_scale=1)
                x += panel_size + gap + bar_w
                paste_panel_with_bar(canvas, right_panel, x, y, right_title, right_cmap, title_scale=1)
                x += panel_size + pair_gap + bar_w
            row_idx += 1
    write_png(out_path, canvas)


def plot_comparison(
    gt: np.ndarray,
    preds: dict[str, np.ndarray],
    obs_pos: np.ndarray,
    obs_mask: np.ndarray,
    time_indices: list[int],
    out_path: Path,
    title: str,
    zoom: tuple[slice, slice] | None,
    show_sensors: bool,
    sensor_size_full: float,
    sensor_size_zoom: float,
    sensor_alpha: float,
    interpolation: str,
    show_axes: bool,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model_names = list(preds.keys())
    n_rows = len(time_indices)
    n_cols = 1 + len(model_names) * 2

    if zoom is None:
        gt_plot = gt
        preds_plot = preds
        sensor_size = sensor_size_full
        extent = EXTENT
    else:
        sy, sx = zoom
        gt_plot = gt[:, sy, sx]
        preds_plot = {name: value[:, sy, sx] for name, value in preds.items()}
        sensor_size = sensor_size_zoom
        extent = None

    conc_vmax = finite_percentile([gt_plot[time_indices]], 99.7)
    err_values = [
        np.abs(preds_plot[name][time_indices] - gt_plot[time_indices]).reshape(-1)
        for name in model_names
    ]
    err_vmax = finite_percentile(err_values, 99.0)
    obs_x, obs_y = zoom_obs_points(obs_pos, obs_mask, zoom)

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(1.72 * n_cols, 1.78 * n_rows),
        squeeze=False,
        constrained_layout=True,
    )
    conc_im = None
    err_im = None
    for row, time_index in enumerate(time_indices):
        gt_ax = axes[row, 0]
        conc_im = gt_ax.imshow(
            gt_plot[time_index],
            origin="lower",
            cmap="turbo",
            vmin=0.0,
            vmax=conc_vmax,
            extent=extent,
            interpolation=interpolation,
        )
        if show_sensors:
            scatter_sensors(gt_ax, obs_x, obs_y, sensor_size, sensor_alpha)
        gt_ax.set_title("GT" if row == 0 else "", fontsize=10)
        gt_ax.set_ylabel("")
        if not show_axes:
            gt_ax.set_xticks([])
            gt_ax.set_yticks([])

        column = 1
        for name in model_names:
            pred_raw = preds_plot[name][time_index]
            err = np.abs(pred_raw - gt_plot[time_index])

            pred_ax = axes[row, column]
            conc_im = pred_ax.imshow(
                pred_raw,
                origin="lower",
                cmap="turbo",
                vmin=0.0,
                vmax=conc_vmax,
                extent=extent,
                interpolation=interpolation,
            )
            if show_sensors:
                scatter_sensors(pred_ax, obs_x, obs_y, sensor_size, sensor_alpha)
            pred_ax.set_title(f"{name} Pred" if row == 0 else "", fontsize=10)
            if not show_axes:
                pred_ax.set_xticks([])
                pred_ax.set_yticks([])

            err_ax = axes[row, column + 1]
            err_im = err_ax.imshow(
                err,
                origin="lower",
                cmap="inferno",
                vmin=0.0,
                vmax=err_vmax,
                extent=extent,
                interpolation=interpolation,
            )
            err_ax.set_title(f"{name} Err" if row == 0 else "", fontsize=10)
            if not show_axes:
                err_ax.set_xticks([])
                err_ax.set_yticks([])
            column += 2

    if title:
        fig.suptitle(title, fontsize=13)
    if conc_im is not None:
        fig.colorbar(conc_im, ax=axes[:, 0::2], shrink=0.72, label="Concentration")
    if err_im is not None:
        fig.colorbar(err_im, ax=axes[:, 2::2], shrink=0.72, label="Abs Error")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".png"), dpi=260)
    fig.savefig(out_path.with_suffix(".pdf"), dpi=260)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    parser.add_argument("--outdir", default="viz_mambano_avbp/final_comparison_1pct")
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--figure-mode", choices=["result"], default="result")
    parser.add_argument("--selection-active-threshold", type=float, default=0.005)
    parser.add_argument(
        "--time-indices",
        default="uniform",
        help="First, middle and last frames; use auto for plume stages or list frame indices.",
    )
    parser.add_argument("--grid-size", type=int, default=128)
    parser.add_argument("--training-samples", type=int, default=4048)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--embed-dim", type=int, default=32)
    parser.add_argument("--c-activation", default="identity", choices=["identity", "sigmoid", "softplus"])
    parser.add_argument("--hide-sensors", action="store_true")
    parser.add_argument("--sensor-size-full", type=float, default=0.45)
    parser.add_argument("--sensor-size-zoom", type=float, default=0.55)
    parser.add_argument("--sensor-alpha", type=float, default=0.55)
    parser.add_argument("--sensor-pixel-radius", type=int, default=0)
    parser.add_argument("--sensor-panels", default="pred", choices=["all", "pred", "none"])
    parser.add_argument("--model-pairs-per-row", type=int, default=4)
    parser.add_argument("--interpolation", default="nearest", choices=["nearest", "bilinear"])
    parser.add_argument("--show-axes", action="store_true")
    parser.add_argument(
        "--layout",
        choices=["temporal", "grouped", "pairs"],
        default="temporal",
        help="temporal: all models in one figure; grouped: one temporal figure per model family; pairs: legacy blocks.",
    )
    parser.add_argument("--temporal-panel-size", type=int, default=112)
    parser.add_argument("--all-in-one-panel-size", type=int, default=108)
    parser.add_argument(
        "--output-scale",
        type=int,
        default=4,
        help="总图输出超采样倍数；默认 4，用于高清 PNG/PDF 和清晰文字。",
    )
    parser.add_argument("--output-dpi", type=int, default=600)
    parser.add_argument(
        "--concentration-gamma",
        type=float,
        default=0.45,
        help="小于 1 会增强低浓度区域；所有模型仍共用同一数值范围。",
    )
    parser.add_argument(
        "--error-gamma",
        type=float,
        default=0.75,
        help="误差图颜色映射指数；小于 1 会增强低误差纹理。",
    )
    parser.add_argument("--temporal-models-per-row", type=int, default=2)
    parser.add_argument(
        "--color-schemes",
        nargs="+",
        choices=list(COLOR_SCHEMES),
        default=["viridis"],
        help="为 temporal 总图输出一套或多套配色；默认使用紫底蓝青绿黄的 viridis 方案。",
    )
    parser.add_argument(
        "--temporal-spatial-view",
        choices=["full", "zoom", "both"],
        default="full",
    )
    parser.add_argument(
        "--temporal-observations",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Show sparse observations as a separate temporal row.",
    )
    parser.add_argument(
        "--temporal-errors",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also save a separate temporal absolute-error figure.",
    )
    parser.add_argument(
        "--temporal-overlay-sensors",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Overlay sensors on every prediction panel; disabled by default to avoid occlusion.",
    )
    parser.add_argument("--ours-ckpt", default=DEFAULT_OURS_CKPT)
    parser.add_argument(
        "--include-dmpigcn",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="启用真正的 DM-PIGCN/PIGCN 加载入口，不再把它当成 mambano 权重。",
    )
    parser.add_argument("--dmpigcn-ckpt", default=DEFAULT_DMPIGCN_CKPT)
    parser.add_argument(
        "--dmpigcn-current-frame-ckpt",
        default=None,
        help="显式指定 history_steps_k=0 的 DM-PIGCN 权重；未指定时默认自动查找最新导出权重。",
    )
    parser.add_argument("--dmpigcn-checkpoint-dir", default=DEFAULT_DMPIGCN_CHECKPOINT_DIR)
    parser.add_argument(
        "--dmpigcn-current-frame-output-root",
        default=DEFAULT_DMPIGCN_CURRENT_FRAME_OUTPUT_ROOT,
    )
    parser.add_argument(
        "--auto-dmpigcn-current-frame",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--require-complete-dmpigcn",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="DM-PIGCN 缺少任一目标时间帧时停止，避免最终总图静默少一个模型。",
    )
    parser.add_argument("--dmpigcn-repo", default=DEFAULT_DMPIGCN_REPO)
    parser.add_argument("--dmpigcn-config", default=None)
    parser.add_argument("--dmpigcn-output-root", default=DEFAULT_DMPIGCN_OUTPUT_ROOT)
    parser.add_argument("--dmpigcn-ratio", default="1")
    parser.add_argument("--split", "--dmpigcn-split", default="test", choices=["valid", "test"],
                        help="Select the same held-out partition for all models.")
    parser.add_argument("--lmo-ckpt", default=DEFAULT_LMO_CKPT)
    parser.add_argument("--pinn-ckpt", default=DEFAULT_PINN_CKPT)
    parser.add_argument("--recfno-ckpt", default=DEFAULT_RECFNO_CKPT)
    parser.add_argument("--lstm-ckpt", default=DEFAULT_LSTM_CKPT)
    parser.add_argument("--extended-runs-root", default=DEFAULT_EXTENDED_RUNS_ROOT)
    parser.add_argument("--include-extended-trainable", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-traditional", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--extended-trainable-names",
        nargs="+",
        default=[spec.name for spec in EXTENDED_TRAINABLE_SPECS],
        choices=[spec.name for spec in EXTENDED_TRAINABLE_SPECS],
    )
    parser.add_argument(
        "--traditional-methods",
        nargs="+",
        default=[method for _title, method in TRADITIONAL_METHODS],
        choices=[method for _title, method in TRADITIONAL_METHODS],
    )
    parser.add_argument(
        "--ignore-traditional-ckpt-args",
        action="store_true",
        help="传统方法使用当前默认参数，而不是 checkpoint 中保存的参数。",
    )
    parser.add_argument("--render-backend", choices=["png", "matplotlib"], default="png")
    args = parser.parse_args()

    from train import evaluation_concentration, build_loaders, forward_model

    data_root = Path(args.data_root)
    if not data_root.is_file():
        raise FileNotFoundError(f"数据文件不存在: {data_root}")
    if args.selection_active_threshold < 0:
        raise ValueError("selection-active-threshold 必须大于等于 0。")
    if args.model_pairs_per_row <= 0:
        raise ValueError("model-pairs-per-row 必须大于 0。")
    if args.temporal_panel_size < 64:
        raise ValueError("temporal-panel-size 必须大于等于 64。")
    if args.all_in_one_panel_size < 40:
        raise ValueError("all-in-one-panel-size 必须大于等于 40。")
    if args.output_scale <= 0:
        raise ValueError("output-scale 必须大于 0。")
    if args.output_dpi <= 0:
        raise ValueError("output-dpi 必须大于 0。")
    if args.concentration_gamma <= 0:
        raise ValueError("concentration-gamma 必须大于 0。")
    if args.error_gamma <= 0:
        raise ValueError("error-gamma 必须大于 0。")
    if args.temporal_models_per_row <= 0:
        raise ValueError("temporal-models-per-row 必须大于 0。")
    if args.layout in {"temporal", "grouped"} and args.render_backend != "png":
        raise ValueError("时序布局使用稳定的纯 PNG 后端，请设置 --render-backend png。")
    extended_runs_root = Path(args.extended_runs_root)
    if (args.include_extended_trainable or args.include_traditional) and not extended_runs_root.is_dir():
        raise FileNotFoundError(f"扩展基线结果目录不存在: {extended_runs_root}")

    auto_time_indices = args.time_indices.strip().lower() == "auto"
    requested_time_indices = parse_time_indices(args.time_indices, args.seq_len)
    preflight_current_frame_ckpt: Path | None = None
    if args.include_dmpigcn:
        if args.dmpigcn_current_frame_ckpt:
            preflight_current_frame_ckpt = Path(args.dmpigcn_current_frame_ckpt).expanduser()
            if not preflight_current_frame_ckpt.is_file():
                raise FileNotFoundError(
                    f"current-frame DM-PIGCN checkpoint 不存在: {preflight_current_frame_ckpt}"
                )
        elif args.auto_dmpigcn_current_frame:
            preflight_current_frame_ckpt = find_dmpigcn_current_frame_checkpoint(
                Path(args.dmpigcn_checkpoint_dir).expanduser()
            )
        if args.require_complete_dmpigcn and len(requested_time_indices) > 1:
            if preflight_current_frame_ckpt is None:
                raise RuntimeError("Specify --dmpigcn-current-frame-ckpt for a multi-frame comparison.")
            print(f"[DM-PIGCN Preflight] current-frame checkpoint={preflight_current_frame_ckpt}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")
    print(f"[Data] {data_root}")

    _, validation_loader, test_loader = build_loaders(
        batch_size=1,
        training_samples=args.training_samples,
        grid_size=args.grid_size,
        data_root=str(data_root),
        num_workers=args.num_workers,
        stride=args.stride,
        seq_len=args.seq_len,
    )
    loader = test_loader if args.split == "test" else validation_loader
    sample_index = args.sample_index
    batch = next_sample(loader, sample_index)
    max_sensors = int(batch[2].shape[2])
    obs_values_np = tensor_to_array(batch[2])[0, :, :, 0]
    mno_scenario_id = get_mno_scenario_id(loader, sample_index)
    print(
        f"[Sample] split={args.split} sample_index={sample_index:03d} "
        f"scenario_id={mno_scenario_id}"
    )
    print("[Alignment] LIFT/LMO/PINN/RecFNO/LSTM/trainable/traditional 全部复用这一个 MNO batch。")

    ckpts = {
        "Ours": ("mambano", args.ours_ckpt),
        "LMO": ("lmo", args.lmo_ckpt),
        "PINN": ("pinn", args.pinn_ckpt),
        "RecFNO": ("recfno", args.recfno_ckpt),
        "LSTM": ("lstm", args.lstm_ckpt),
    }

    preds: dict[str, np.ndarray] = {}
    gt_np: np.ndarray | None = None
    obs_pos_px: np.ndarray | None = None
    obs_mask_np: np.ndarray | None = None
    with torch.no_grad():
        for name, (algo, ckpt_path) in ckpts.items():
            model = build_one_model(algo, device=device, grid_size=args.grid_size, embed_dim=args.embed_dim)
            load_state(model, ckpt_path, device=device, data_partition=loader.dataset.data_partition)
            pred_c, _pred_src, _src_is_logit, target, obs_bundle, *_ = forward_model(
                model, batch, device, need_obs_dim=3
            )
            pred_c = evaluation_concentration(pred_c, args.c_activation)
            preds[name] = tensor_to_array(pred_c)[0, :, 0]
            if gt_np is None:
                gt_np = tensor_to_array(target)[0, :, 0]
                obs_pos_norm, _obs_val, obs_mask = obs_bundle
                obs_pos_px = tensor_to_array(obs_pos_norm)[0].copy()
                obs_pos_px[:, 0] *= args.grid_size - 1
                obs_pos_px[:, 1] *= args.grid_size - 1
                obs_mask_np = tensor_to_array(obs_mask, dtype=np.float32)[0] > 0.5
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if args.include_extended_trainable:
            for spec_name in args.extended_trainable_names:
                spec = EXTENDED_TRAINABLE_BY_NAME[spec_name]
                ckpt = trainable_ckpt_path(extended_runs_root, spec)
                model = build_extended_trainable_model(
                    spec,
                    device=device,
                    grid_size=args.grid_size,
                    max_sensors=max_sensors,
                    ckpt_path=ckpt,
                )
                load_state(model, str(ckpt), device=device, data_partition=loader.dataset.data_partition)
                pred_c, _pred_src, _src_is_logit, _target, _obs_bundle, *_ = forward_model(
                    model, batch, device, need_obs_dim=3
                )
                pred_c = evaluation_concentration(pred_c, args.c_activation)
                preds[spec.title] = tensor_to_array(pred_c)[0, :, 0]
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    assert gt_np is not None
    for label, values in {"target": gt_np, **preds}.items():
        if not np.isfinite(values).all():
            raise ValueError(f"{label}: nonfinite values in comparison")
    assert obs_pos_px is not None
    assert obs_mask_np is not None

    time_indices = (
        select_temporal_stage_indices(gt_np, args.selection_active_threshold)
        if auto_time_indices
        else list(requested_time_indices)
    )
    if any(value >= gt_np.shape[0] for value in time_indices):
        raise ValueError(
            f"time-indices={time_indices} exceeds loaded sequence length {gt_np.shape[0]}."
        )

    dmpigcn_pred: np.ndarray | None = None
    available_dmpigcn_times: list[int] = []
    missing_dmpigcn_times: list[int] = []
    if args.include_dmpigcn:
        dmpigcn_repo = Path(args.dmpigcn_repo).expanduser()
        dmpigcn_ckpt = Path(args.dmpigcn_ckpt).expanduser()
        dmpigcn_output_root = args.dmpigcn_output_root
        current_frame_ckpt = preflight_current_frame_ckpt
        if current_frame_ckpt is not None:
            dmpigcn_ckpt = current_frame_ckpt
            dmpigcn_output_root = args.dmpigcn_current_frame_output_root
            print(f"[DM-PIGCN] 使用 current-frame checkpoint: {dmpigcn_ckpt}")
        else:
            print(
                "[DM-PIGCN] 未发现 current-frame(h0) 导出权重，将检查旧 h7 权重；"
                "旧权重通常无法覆盖全部目标时间帧。"
            )
        if not dmpigcn_repo.is_dir():
            raise FileNotFoundError(f"DM-PIGCN 仓库不存在: {dmpigcn_repo}")
        if not dmpigcn_ckpt.is_file():
            raise FileNotFoundError(f"DM-PIGCN checkpoint 不存在: {dmpigcn_ckpt}")
        dmpigcn_config = resolve_dmpigcn_config(
            repo_dir=dmpigcn_repo,
            checkpoint_path=dmpigcn_ckpt,
            config_text=args.dmpigcn_config,
            output_root_text=dmpigcn_output_root,
            ratio_text=args.dmpigcn_ratio,
        )
        dmpigcn_pred = predict_dmpigcn_sequence(
            repo_dir=dmpigcn_repo,
            config_path=dmpigcn_config,
            checkpoint_path=dmpigcn_ckpt,
            data_root=data_root,
            device=device,
            split=args.split,
            window_offset=loader.dataset.index_table[sample_index][1],
            scenario_id=mno_scenario_id,
            grid_size=args.grid_size,
            requested_time_indices=time_indices,
        )
        missing_dmpigcn_times = [
            value
            for value in time_indices
            if value >= dmpigcn_pred.shape[0] or not has_any_finite(dmpigcn_pred[value])
        ]
        available_dmpigcn_times = [
            index
            for index in range(dmpigcn_pred.shape[0])
            if has_any_finite(dmpigcn_pred[index])
        ]
        print(f"[Alignment] DM-PIGCN 通过 scenario_id={mno_scenario_id} + time_index 对齐，不按它自己仓库里的 sample 序号取图。")
        if missing_dmpigcn_times:
            message = (
                "DM-PIGCN 无法覆盖最终图的全部时间帧："
                f"缺失={missing_dmpigcn_times}，可用={available_dmpigcn_times}。"
                "请先运行 experiments/baselines/run_dmpigcn_current_frame_1pct.py 完成 h0 训练并导出权重，"
                "或用 --dmpigcn-current-frame-ckpt 和 --dmpigcn-config 指定已完成的 h0 实验。"
            )
            if args.require_complete_dmpigcn:
                raise RuntimeError(message)
            print(f"[DM-PIGCN] {message}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if args.include_traditional:
        selected_traditional = [
            (title, method)
            for title, method in TRADITIONAL_METHODS
            if method in set(args.traditional_methods)
        ]
        preds.update(
            predict_traditional_for_batch(
                batch,
                extended_runs_root,
                selected_traditional,
                args.grid_size,
                ignore_saved_args=args.ignore_traditional_ckpt_args,
            )
        )

    outdir = Path(args.outdir)
    output_stem = make_output_stem(sample_index, mno_scenario_id)
    show_sensors = (not args.hide_sensors) and args.sensor_panels != "none"
    zoom = make_zoom_slices(gt_np, threshold=0.005, pad=10)
    preds_without_dmpigcn = dict(preds)
    preds_with_dmpigcn = dict(preds_without_dmpigcn)
    if dmpigcn_pred is not None:
        preds_with_dmpigcn = {
            "Ours": preds_without_dmpigcn["Ours"],
            "DM-PIGCN": dmpigcn_pred,
            **{name: value for name, value in preds_without_dmpigcn.items() if name != "Ours"},
        }

    def render_pair(current_preds: dict[str, np.ndarray], current_time_indices: list[int], stem: str) -> None:
        if args.render_backend == "png":
            plot_comparison_png(
                gt=gt_np,
                preds=current_preds,
                obs_pos=obs_pos_px,
                obs_mask=obs_mask_np,
                time_indices=current_time_indices,
                out_path=outdir / f"{stem}_full.png",
                zoom=None,
                show_sensors=show_sensors,
                sensor_radius=args.sensor_pixel_radius,
                sensor_alpha=args.sensor_alpha,
                sensor_panels=args.sensor_panels,
                interpolation=args.interpolation,
                model_pairs_per_row=args.model_pairs_per_row,
            )
            plot_comparison_png(
                gt=gt_np,
                preds=current_preds,
                obs_pos=obs_pos_px,
                obs_mask=obs_mask_np,
                time_indices=current_time_indices,
                out_path=outdir / f"{stem}_zoom.png",
                zoom=zoom,
                show_sensors=show_sensors,
                sensor_radius=args.sensor_pixel_radius,
                sensor_alpha=args.sensor_alpha,
                sensor_panels=args.sensor_panels,
                interpolation=args.interpolation,
                model_pairs_per_row=args.model_pairs_per_row,
            )
        else:
            plot_comparison(
                gt=gt_np,
                preds=current_preds,
                obs_pos=obs_pos_px,
                obs_mask=obs_mask_np,
                time_indices=current_time_indices,
                out_path=outdir / f"{stem}_full",
                title="",
                zoom=None,
                show_sensors=show_sensors,
                sensor_size_full=args.sensor_size_full,
                sensor_size_zoom=args.sensor_size_zoom,
                sensor_alpha=args.sensor_alpha,
                interpolation=args.interpolation,
                show_axes=args.show_axes,
            )
            plot_comparison(
                gt=gt_np,
                preds=current_preds,
                obs_pos=obs_pos_px,
                obs_mask=obs_mask_np,
                time_indices=current_time_indices,
                out_path=outdir / f"{stem}_zoom",
                title="",
                zoom=zoom,
                show_sensors=show_sensors,
                sensor_size_full=args.sensor_size_full,
                sensor_size_zoom=args.sensor_size_zoom,
                sensor_alpha=args.sensor_alpha,
                interpolation=args.interpolation,
                show_axes=args.show_axes,
            )

    def render_temporal(
        current_preds: dict[str, np.ndarray],
        current_time_indices: list[int],
        stem: str,
        only_groups: set[str] | None = None,
    ) -> None:
        views: list[tuple[str, tuple[slice, slice] | None]] = []
        if args.temporal_spatial_view in {"full", "both"}:
            views.append(("full", None))
        if args.temporal_spatial_view in {"zoom", "both"}:
            views.append(("zoom", zoom))
        groups = temporal_groups(current_preds)
        for group_name, model_names in groups:
            if only_groups is not None and group_name not in only_groups:
                continue
            group_preds = {name: current_preds[name] for name in model_names}
            for view_name, current_zoom in views:
                print(
                    f"[Render] temporal {view_name}/{group_name} "
                    f"models={model_names} time_indices={current_time_indices}"
                )
                plot_temporal_grid_png(
                    gt=gt_np,
                    preds=group_preds,
                    obs_pos=obs_pos_px,
                    obs_values=obs_values_np,
                    obs_mask=obs_mask_np,
                    time_indices=current_time_indices,
                    out_path=outdir / f"{stem}_temporal_{view_name}_{group_name}_pred.png",
                    zoom=current_zoom,
                    interpolation=args.interpolation,
                    panel_size=args.temporal_panel_size,
                    kind="prediction",
                    include_observations=args.temporal_observations,
                    overlay_sensors=args.temporal_overlay_sensors and show_sensors,
                    sensor_radius=args.sensor_pixel_radius,
                    sensor_alpha=args.sensor_alpha,
                )
                if args.temporal_errors:
                    plot_temporal_grid_png(
                        gt=gt_np,
                        preds=group_preds,
                        obs_pos=obs_pos_px,
                        obs_values=obs_values_np,
                        obs_mask=obs_mask_np,
                        time_indices=current_time_indices,
                        out_path=outdir / f"{stem}_temporal_{view_name}_{group_name}_error.png",
                        zoom=current_zoom,
                        interpolation=args.interpolation,
                        panel_size=args.temporal_panel_size,
                        kind="error",
                        include_observations=False,
                        overlay_sensors=False,
                        sensor_radius=0,
                        sensor_alpha=0.0,
                    )

    def render_all_in_one(
        current_preds: dict[str, np.ndarray],
        current_time_indices: list[int],
        stem: str,
    ) -> None:
        views: list[tuple[str, tuple[slice, slice] | None]] = []
        if args.temporal_spatial_view in {"full", "both"}:
            views.append(("full", None))
        if args.temporal_spatial_view in {"zoom", "both"}:
            views.append(("zoom", zoom))
        for view_name, current_zoom in views:
            for scheme_name in args.color_schemes:
                print(
                    f"[Render] all-in-one {view_name} scheme={scheme_name} "
                    f"models={list(current_preds.keys())} time_indices={current_time_indices}"
                )
                plot_all_models_temporal_png(
                    gt=gt_np,
                    preds=current_preds,
                    obs_pos=obs_pos_px,
                    obs_values=obs_values_np,
                    obs_mask=obs_mask_np,
                    time_indices=current_time_indices,
                    out_path=outdir
                    / f"{stem}_temporal_{view_name}_all_models_{scheme_name}.png",
                    zoom=current_zoom,
                    interpolation=args.interpolation,
                    panel_size=args.all_in_one_panel_size,
                    models_per_row=args.temporal_models_per_row,
                    overlay_sensors=args.temporal_overlay_sensors and show_sensors,
                    sensor_radius=args.sensor_pixel_radius,
                    sensor_alpha=args.sensor_alpha,
                    scheme_name=scheme_name,
                    output_scale=args.output_scale,
                    output_dpi=args.output_dpi,
                    concentration_gamma=args.concentration_gamma,
                    error_gamma=args.error_gamma,
                )

    if args.layout == "temporal":
        if dmpigcn_pred is not None and missing_dmpigcn_times:
            common_time_indices = [value for value in time_indices if value in set(available_dmpigcn_times)]
            print(f"[Render] 完整时序总图暂不含 DM-PIGCN: time_indices={time_indices}")
            render_all_in_one(preds_without_dmpigcn, time_indices, f"{output_stem}_main_sequence")
            if common_time_indices:
                print(f"[Render] 全模型共同时间帧总图: time_indices={common_time_indices}")
                render_all_in_one(
                    preds_with_dmpigcn,
                    common_time_indices,
                    f"{output_stem}_all_models_common",
                )
        else:
            render_all_in_one(preds_with_dmpigcn, time_indices, output_stem)
    elif args.layout == "grouped":
        if dmpigcn_pred is not None and missing_dmpigcn_times:
            common_time_indices = [value for value in time_indices if value in set(available_dmpigcn_times)]
            print(f"[Render] 完整时序分组图暂不含 DM-PIGCN: time_indices={time_indices}")
            render_temporal(preds_without_dmpigcn, time_indices, f"{output_stem}_main_sequence")
            if common_time_indices:
                print(f"[Render] DM-PIGCN 共同时间帧分组图: time_indices={common_time_indices}")
                render_temporal(
                    preds_with_dmpigcn,
                    common_time_indices,
                    f"{output_stem}_all_models_common",
                    only_groups={"core"},
                )
        else:
            render_temporal(preds_with_dmpigcn, time_indices, output_stem)
    else:
        if dmpigcn_pred is not None and missing_dmpigcn_times:
            common_time_indices = [value for value in time_indices if value in set(available_dmpigcn_times)]
            if common_time_indices:
                print(f"[Render] 全模型共同时间帧图: time_indices={common_time_indices}")
                render_pair(preds_with_dmpigcn, common_time_indices, f"{output_stem}_all_models_common")
            print(f"[Render] 主时序图(暂不含 DM-PIGCN): time_indices={time_indices}")
            render_pair(preds_without_dmpigcn, time_indices, f"{output_stem}_main_sequence")
        else:
            render_pair(preds_with_dmpigcn, time_indices, output_stem)
    print(f"[Done] saved to {outdir.resolve()}")


if __name__ == "__main__":
    main()
