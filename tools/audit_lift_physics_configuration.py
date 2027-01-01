"""Read-only audit of the wind, source mask, and physics metadata used by LIFT."""
from __future__ import annotations

import argparse
import json
import math
import shlex
from pathlib import Path

import h5py
import numpy as np
import torch


def option(command: list[str], name: str, default=None):
    try:
        return command[command.index(name) + 1]
    except (ValueError, IndexError):
        return default


def json_safe(value):
    """Convert HDF5/NumPy attribute values into JSON-compatible objects."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return json_safe(value.item())
        return [json_safe(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(
            "data/"
            "avbp_structured_dataset_128_sparse_1pct.h5"
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "runs_avbp/fan_hua_xing/1pct/checkpoints/"
            "best_mambano_smooth_modified_1pct.pth"
        ),
    )
    parser.add_argument(
        "--train-command",
        type=Path,
        default=Path("runs_avbp/fan_hua_xing/1pct/train_command.txt"),
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    u_min = math.inf
    u_max = -math.inf
    v_min = math.inf
    v_max = -math.inf
    max_speed = 0.0
    wind_shapes: set[tuple[int, ...]] = set()
    mask_shapes: set[tuple[int, ...]] = set()
    mask_counts: set[int] = set()
    mask_touches_boundary = False

    with h5py.File(args.data, "r") as reader:
        keys = sorted(key for key in reader if key.startswith("Sample_"))
        if not keys:
            raise ValueError("No Sample_* groups found.")
        attrs = {key: json_safe(value) for key, value in reader.attrs.items()}
        for key in keys:
            group = reader[key]
            u = np.asarray(group["wind_u"][:], dtype=np.float64)
            v = np.asarray(group["wind_v"][:], dtype=np.float64)
            if u.shape != v.shape or not np.isfinite(u).all() or not np.isfinite(v).all():
                raise ValueError(f"Invalid wind arrays in {key}.")
            wind_shapes.add(tuple(u.shape))
            u_min = min(u_min, float(u.min()))
            u_max = max(u_max, float(u.max()))
            v_min = min(v_min, float(v.min()))
            v_max = max(v_max, float(v.max()))
            max_speed = max(max_speed, float(np.sqrt(u * u + v * v).max()))

            mask = np.asarray(group["source_mask"][:], dtype=np.float64)
            mask_shapes.add(tuple(mask.shape))
            binary = mask > 0.5
            binary = np.squeeze(binary)
            if binary.ndim != 2:
                raise ValueError(f"Expected a 2D source_mask in {key}, got {mask.shape}.")
            mask_counts.add(int(binary.sum()))
            mask_touches_boundary |= bool(
                binary[0].any() or binary[-1].any() or binary[:, 0].any() or binary[:, -1].any()
            )

    command = []
    if args.train_command.is_file():
        command = shlex.split(args.train_command.read_text(encoding="utf-8").strip())

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    physics_state = checkpoint.get("physics_state", {}) if isinstance(checkpoint, dict) else {}
    report = {
        "data": str(args.data),
        "samples": len(keys),
        "wind_shapes": sorted(wind_shapes),
        "wind_u_min": u_min,
        "wind_u_max": u_max,
        "wind_v_min": v_min,
        "wind_v_max": v_max,
        "max_abs_wind_component": max(abs(u_min), abs(u_max), abs(v_min), abs(v_max)),
        "max_horizontal_speed": max_speed,
        "source_mask_shapes": sorted(mask_shapes),
        "source_mask_active_counts": sorted(mask_counts),
        "source_mask_touches_boundary": mask_touches_boundary,
        "h5_attributes": attrs,
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": checkpoint.get("epoch") if isinstance(checkpoint, dict) else None,
        "physics_state_keys": sorted(physics_state),
        "D_saved_in_physics_state": "D" in physics_state,
        "training": {
            "seed": option(command, "--seed", "42 (train.py default if omitted)"),
            "pde_dx": option(command, "--pde-dx"),
            "pde_dy": option(command, "--pde-dy"),
            "pde_dt": option(command, "--pde-dt"),
            "pde_diffusivity": option(command, "--pde-diffusivity"),
            "pde_weight": option(command, "--pde-weight"),
            "pde_warmup": option(command, "--pde-warmup"),
            "diff_weight": option(command, "--diff-weight"),
            "diff_start_epoch": option(command, "--diff-start-epoch"),
            "diff_warmup_epochs": option(command, "--diff-warmup-epochs"),
            "loss_all_weight": option(command, "--loss-all-weight"),
            "loss_active_weight": option(command, "--loss-active-weight"),
            "loss_high_weight": option(command, "--loss-high-weight"),
        },
    }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
