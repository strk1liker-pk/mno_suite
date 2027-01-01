from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path
from typing import Any

import h5py


DEFAULT_PATHS = [
    Path("data/avbp_structured_dataset_128.h5"),
    Path("data/avbp_structured_dataset_128_expanded.h5"),
    Path("data/avbp_sparse_ratios"),
    Path(
        "data/"
        "avbp_structured_dataset_128_smooth_sigma1p0.h5"
    ),
    Path(
        "data"
    ),
    Path(
        "data/"
        "avbp_resolution_transfer_smooth_sigma1p0"
    ),
]


def discover(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for path in paths:
        if path.is_file() and path.suffix.lower() in {".h5", ".hdf5"}:
            files.append(path.resolve())
        elif path.is_dir():
            files.extend(sorted(item.resolve() for item in path.glob("*.h5")))
        else:
            print(f"[Missing] {path}", flush=True)
    return list(dict.fromkeys(files))


def sample_keys(reader: h5py.File) -> list[str]:
    keys = [key for key in reader.keys() if key.startswith("Sample_")]
    return sorted(keys, key=lambda key: int(key.rsplit("_", 1)[1]))


def shape_text(value: Any) -> str:
    return "x".join(str(dim) for dim in value.shape)


def role_for(path: Path) -> str:
    text = str(path).lower()
    if "sparse_fixed" in path.name.lower() or "resolution_datasets" in text:
        return "derived multi-resolution transfer test dataset"
    if "sparse" in path.name.lower() and "smooth" in text:
        return "CURRENT smooth target + sparse observations (training/evaluation)"
    if "smooth_sigma" in path.name.lower():
        return "smooth full-field windows (parent of current sparse datasets)"
    if "sparse" in path.name.lower():
        return "legacy raw-target sparse observations"
    if "expanded" in path.name.lower():
        return "legacy expanded/sliding-window dataset"
    return "128-grid structured base dataset"


def scalar_attr(attrs: h5py.AttributeManager, key: str, default: Any = "") -> Any:
    value = attrs.get(key, default)
    return value.item() if hasattr(value, "item") else value


def inspect_file(path: Path, progress_every: int) -> dict[str, Any]:
    print(f"\n[Audit] {path}", flush=True)
    with h5py.File(path, "r") as reader:
        keys = sample_keys(reader)
        if not keys:
            raise ValueError(f"没有 Sample_* 组: {path}")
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
            "role": role_for(path),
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
    parser = argparse.ArgumentParser(description="Read-only audit of AVBP H5 dataset lineage and shapes.")
    parser.add_argument("--paths", nargs="*", type=Path, default=DEFAULT_PATHS)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("runs_avbp/dataset_audit/avbp_h5_inventory.csv"),
    )
    parser.add_argument("--progress-every", type=int, default=1000)
    args = parser.parse_args()

    files = discover(args.paths)
    if not files:
        raise FileNotFoundError("没有发现可审计的 H5 文件。")
    print(f"[Plan] H5 files={len(files)}", flush=True)
    rows = [inspect_file(path, args.progress_every) for path in files]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n[Saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
