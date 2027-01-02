from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path
from typing import Any

import h5py

from datasets.gas import validate_record
from datasets.preparation._fields import ordered_keys


def discover(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for path in paths:
        if path.is_file():
            files.append(path.resolve())
        elif path.is_dir():
            matches = sorted(p.resolve() for p in path.iterdir()
                             if p.is_file() and p.suffix.lower() in {".h5", ".hdf5"})
            if not matches:
                raise FileNotFoundError(f"No HDF5 files in {path}")
            files.extend(matches)
        else:
            raise FileNotFoundError(f"Input path does not exist: {path}")
    return list(dict.fromkeys(files))


def shape_text(value: Any) -> str:
    return "x".join(str(dim) for dim in value.shape)


def role_for(reader: h5py.File, first: h5py.Group) -> str:
    if "resolution_derivation" in reader.attrs:
        return "resolution transfer"
    if "layout_family" in reader.attrs:
        return "sensor layout"
    return "sparse observations" if "sparse_coords" in first else "dense windows"


def scalar_attr(attrs: h5py.AttributeManager, key: str, default: Any = "") -> Any:
    value = attrs.get(key, default)
    return value.item() if hasattr(value, "item") else value


def inspect_file(path: Path, progress_every: int) -> dict[str, Any]:
    print(f"\n[Audit] {path}", flush=True)
    with h5py.File(path, "r") as reader:
        keys = ordered_keys(reader)
        first = reader[keys[0]]
        shapes = {
            name: shape_text(first[name])
            for name in (
                "full_concentration",
                "sparse_values",
                "sparse_coords",
                "wind_u",
                "wind_v",
                "source_mask",
            )
            if name in first
        }
        frame_starts: set[int] = set()
        frame_ends: set[int] = set()
        mask_ids: set[int] = set()
        sensor_counts: Counter[int] = Counter()
        for index, key in enumerate(keys, start=1):
            group = reader[key]
            if "sparse_coords" in first or "sparse_coords" in group or "sparse_values" in group:
                validate_record(group, first["full_concentration"].shape[-1])
            elif "full_concentration" not in group or group["full_concentration"].ndim != 3:
                raise ValueError(f"{path}:{key}: expected full_concentration [T,H,W]")
            if "frame_start" in group.attrs:
                frame_starts.add(int(group.attrs["frame_start"]))
            if "frame_end" in group.attrs:
                frame_ends.add(int(group.attrs["frame_end"]))
            if "mask_id" in group.attrs:
                mask_ids.add(int(group.attrs["mask_id"]))
            if "sparse_coords" in group:
                sensor_counts[int(group["sparse_coords"].shape[0])] += 1
            if progress_every > 0 and index % progress_every == 0:
                print(f"[Audit Progress] {path.name}: {index}/{len(keys)} groups", flush=True)

        full_shape = first["full_concentration"].shape if "full_concentration" in first else ()
        grid = "unknown"
        seq_len = "unknown"
        if len(full_shape) >= 3:
            seq_len = int(full_shape[0])
            grid = f"{int(full_shape[-2])}x{int(full_shape[-1])}"
        source_dataset = str(scalar_attr(reader.attrs, "source_dataset", ""))
        row = {
            "path": str(path),
            "role": role_for(reader, first),
            "file_gib": path.stat().st_size / (1024 ** 3),
            "samples": len(keys),
            "grid": grid,
            "seq_len": scalar_attr(reader.attrs, "seq_len", seq_len),
            "window_stride": scalar_attr(reader.attrs, "window_stride", ""),
            "unique_frame_starts": len(frame_starts),
            "frame_start_min": min(frame_starts) if frame_starts else "",
            "frame_end_max": max(frame_ends) if frame_ends else "",
            "masks_per_window_attr": scalar_attr(reader.attrs, "masks_per_window", ""),
            "unique_mask_ids": len(mask_ids),
            "sensor_counts": ";".join(str(value) for value in sorted(sensor_counts)),
            "sparsity_ratio": scalar_attr(reader.attrs, "sparsity_ratio", ""),
            "target_type": scalar_attr(reader.attrs, "target_type", ""),
            "resolution_derivation": scalar_attr(reader.attrs, "resolution_derivation", ""),
            "source_grid_size": scalar_attr(reader.attrs, "source_grid_size", ""),
            "coordinate_collision_mean": scalar_attr(
                reader.attrs,
                "mean_coordinate_collisions_per_sample",
                "",
            ),
            "coordinate_collision_max": scalar_attr(
                reader.attrs,
                "max_coordinate_collisions_per_sample",
                "",
            ),
            "source_dataset": source_dataset,
            "first_sample_shapes": ";".join(f"{key}={value}" for key, value in shapes.items()),
        }

    print(
        f"[Result] role={row['role']} | samples={row['samples']} | grid={row['grid']} "
        f"| T={row['seq_len']} | stride={row['window_stride'] or '?'} "
        f"| windows={row['unique_frame_starts']} | masks={row['unique_mask_ids']} "
        f"| sensors={row['sensor_counts'] or 'none'} "
        f"| collisions(mean/max)={row['coordinate_collision_mean'] or 0}/"
        f"{row['coordinate_collision_max'] or 0}",
        flush=True,
    )
    print(f"[Shapes] {row['first_sample_shapes']}", flush=True)
    if source_dataset:
        print(f"[Source] {source_dataset}", flush=True)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect structured HDF5 metadata and shapes.")
    parser.add_argument("--data-root", "--paths", dest="paths", nargs="+", type=Path, required=True)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("runs/dataset_audit/inventory.csv"),
    )
    parser.add_argument("--progress-every", type=int, default=1000)
    args = parser.parse_args()

    files = discover(args.paths)
    if not files:
        raise FileNotFoundError("No HDF5 files were supplied.")
    print(f"[Plan] H5 files={len(files)}", flush=True)
    rows = [inspect_file(path, args.progress_every) for path in files]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n[Saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
