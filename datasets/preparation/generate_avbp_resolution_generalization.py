from __future__ import annotations

import hashlib
import argparse
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F


DEFAULT_SOURCE = Path(
    "data/avbp_structured_dataset_128_sparse_1pct.h5"
)
DEFAULT_OUTDIR = Path(
    "data/"
    "avbp_resolution_transfer_smooth_sigma1p0"
)


def parse_resolutions(text: str) -> list[int]:
    values = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not values or any(value <= 1 for value in values):
        raise ValueError("--resolutions必须包含大于1的整数。")
    if len(values) != len(set(values)):
        raise ValueError("--resolutions不能重复。")
    return values


def format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:d}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes:d}m{secs:02d}s"
    return f"{secs:d}s"


def sample_keys(reader: h5py.File) -> list[str]:
    keys = [key for key in reader.keys() if key.startswith("Sample_")]
    return sorted(keys, key=lambda key: int(key.rsplit("_", 1)[1]))


def copy_attributes(source: h5py.AttributeManager, target: h5py.AttributeManager) -> None:
    for key, value in source.items():
        target[key] = value


def resize_field(values: np.ndarray, target_size: int, mode: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    original_ndim = array.ndim
    if original_ndim == 2:
        tensor = torch.from_numpy(array[None, None])
    elif original_ndim == 3:
        tensor = torch.from_numpy(array[:, None])
    else:
        raise ValueError(f"仅支持[H,W]或[T,H,W]场，得到shape={array.shape}")
    if mode == "nearest":
        resized = F.interpolate(tensor, size=(target_size, target_size), mode=mode)
    else:
        resized = F.interpolate(
            tensor,
            size=(target_size, target_size),
            mode=mode,
            align_corners=True,
        )
    result = resized[:, 0].cpu().numpy().astype(np.float32)
    return result[0] if original_ndim == 2 else result


def remap_coords(coords: np.ndarray, source_size: int, target_size: int) -> np.ndarray:
    source = np.asarray(coords, dtype=np.float64)
    scale = float(target_size - 1) / float(source_size - 1)
    mapped = np.rint(source * scale).astype(np.int32)
    return np.clip(mapped, 0, target_size - 1)


def output_complete(
    path: Path,
    source: Path,
    target_size: int,
    expected_samples: int,
) -> bool:
    if not path.is_file():
        return False
    try:
        with h5py.File(path, "r") as reader:
            keys = sample_keys(reader)
            return (
                bool(reader.attrs.get("generation_complete", False))
                and reader.attrs.get("field_identity") == "source_arrays"
                and int(reader.attrs.get("grid_size", -1)) == target_size
                and int(reader.attrs.get("total_samples", -1)) == expected_samples
                and Path(str(reader.attrs.get("source_dataset", ""))).resolve() == source.resolve()
                and len(keys) == expected_samples
                and tuple(reader[keys[0]]["full_concentration"].shape[-2:])
                == (target_size, target_size)
            )
    except (OSError, KeyError, ValueError):
        return False


def create_dataset(
    source_path: Path,
    output_path: Path,
    target_size: int,
    field_mode: str,
    compression: str | None,
    progress_every: int,
    overwrite: bool,
) -> None:
    with h5py.File(source_path, "r") as source:
        keys = sample_keys(source)
        if not keys:
            raise ValueError(f"源H5没有Sample_*组: {source_path}")
        first = source[keys[0]]
        source_shape = tuple(first["full_concentration"].shape)
        if len(source_shape) != 3 or source_shape[-2] != source_shape[-1]:
            raise ValueError(f"full_concentration必须为[T,H,W]方形场，得到{source_shape}")
        source_size = int(source_shape[-1])
        if target_size == source_size:
            raise ValueError(f"目标分辨率{target_size}与源分辨率相同，无需生成。")
        if output_complete(output_path, source_path, target_size, len(keys)) and not overwrite:
            print(f"[SKIP] 已完整生成: {output_path}", flush=True)
            return

        output_path.parent.mkdir(parents=True, exist_ok=True)
        partial_path = output_path.with_suffix(output_path.suffix + ".partial")
        started = time.time()
        window_anchors: dict[str, str] = {}
        collision_counts: list[int] = []

        print(
            f"[Build] source={source_size}x{source_size} target={target_size}x{target_size} "
            f"samples={len(keys)} mode={field_mode}",
            flush=True,
        )
        with h5py.File(partial_path, "w") as target:
            copy_attributes(source.attrs, target.attrs)
            target.attrs["generation_complete"] = False
            target.attrs["grid_size"] = int(target_size)
            target.attrs["source_grid_size"] = int(source_size)
            target.attrs["total_samples"] = int(len(keys))
            target.attrs["source_dataset"] = str(source_path.resolve())
            target.attrs["resolution_derivation"] = "resampled_from_structured_128_grid"
            target.attrs["field_resample_mode"] = field_mode
            target.attrs["field_resample_align_corners"] = True
            target.attrs["source_mask_resample_mode"] = "nearest"
            target.attrs["sensor_coordinate_mapping"] = "round((target-1)/(source-1)*coord)"
            target.attrs["sparse_values_policy"] = "preserved_from_source_measurements"

            shared = target.create_group("_shared_resolution_fields")
            target.attrs["field_identity"] = "source_arrays"

            for index, key in enumerate(keys, start=1):
                source_group = source[key]
                # Frame numbers can repeat across LES runs, layouts and source variants.
                fields = {name: np.asarray(source_group[name][:], dtype=np.float32)
                          for name in ("full_concentration", "wind_u", "wind_v", "source_mask")}
                digest = hashlib.sha256()
                for field in fields.values():
                    digest.update(str(field.shape).encode())
                    digest.update(field.tobytes())
                window_key = digest.hexdigest()
                if window_key not in window_anchors:
                    window_group = shared.create_group(window_key)
                    window_group.create_dataset(
                        "source_mask", data=resize_field(fields["source_mask"], target_size, "nearest"),
                        compression=compression,
                    )
                    concentration = resize_field(fields["full_concentration"], target_size, field_mode)
                    window_group.create_dataset(
                        "full_concentration",
                        data=concentration,
                        compression=compression,
                    )
                    for wind_name in ("wind_u", "wind_v"):
                        window_group.create_dataset(
                            wind_name,
                            data=fields[wind_name],
                            compression=compression,
                        )
                    window_anchors[window_key] = window_group.name

                target_group = target.create_group(key)
                copy_attributes(source_group.attrs, target_group.attrs)
                mapped_coords = remap_coords(
                    source_group["sparse_coords"][:],
                    source_size,
                    target_size,
                )
                collision_count = int(mapped_coords.shape[0] - np.unique(mapped_coords, axis=0).shape[0])
                collision_counts.append(collision_count)
                target_group.attrs["coordinate_collision_count"] = collision_count
                target_group.create_dataset("sparse_coords", data=mapped_coords, compression=compression)
                target_group.create_dataset(
                    "sparse_values",
                    data=np.asarray(source_group["sparse_values"][:], dtype=np.float32),
                    compression=compression,
                )
                anchor = target[window_anchors[window_key]]
                target_group["full_concentration"] = anchor["full_concentration"]
                target_group["wind_u"] = anchor["wind_u"]
                target_group["wind_v"] = anchor["wind_v"]
                target_group["source_mask"] = anchor["source_mask"]

                if index % progress_every == 0 or index == len(keys):
                    elapsed = time.time() - started
                    speed = index / max(elapsed, 1e-12)
                    eta = (len(keys) - index) / max(speed, 1e-12)
                    print(
                        f"[Progress] {target_size}x{target_size} samples={index}/{len(keys)} "
                        f"windows={len(window_anchors)} speed={speed:.2f}/s "
                        f"elapsed={format_duration(elapsed)} eta={format_duration(eta)}",
                        flush=True,
                    )

            target.attrs["unique_temporal_windows"] = int(len(window_anchors))
            target.attrs["max_coordinate_collisions_per_sample"] = int(max(collision_counts, default=0))
            target.attrs["mean_coordinate_collisions_per_sample"] = float(
                np.mean(collision_counts) if collision_counts else 0.0
            )
            target.attrs["generation_complete"] = True
            target.flush()

    partial_path.replace(output_path)
    print(
        f"[Saved] {output_path} | samples={len(keys)} unique_windows={len(window_anchors)} "
        f"collision_mean={np.mean(collision_counts):.3f} collision_max={max(collision_counts)} "
        f"elapsed={format_duration(time.time() - started)}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="从正式128网格H5生成64/256多分辨率迁移测试集。"
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--resolutions", type=parse_resolutions, default=parse_resolutions("64,256"))
    parser.add_argument("--field-mode", choices=["bilinear", "bicubic"], default="bilinear")
    parser.add_argument("--compression", choices=["gzip", "lzf", "none"], default="gzip")
    parser.add_argument("--progress-every", type=int, default=250)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not args.source.is_file():
        raise FileNotFoundError(f"128x128源H5不存在: {args.source}")
    if args.progress_every <= 0:
        raise ValueError("--progress-every必须为正整数。")
    compression = None if args.compression == "none" else args.compression
    print(
        f"[Plan] source={args.source} targets={args.resolutions} "
        f"method={args.field_mode}/align_corners",
        flush=True,
    )
    for resolution in args.resolutions:
        output_path = args.outdir / f"avbp_structured_dataset_{resolution}_sparse_fixed164.h5"
        create_dataset(
            source_path=args.source.resolve(),
            output_path=output_path,
            target_size=resolution,
            field_mode=args.field_mode,
            compression=compression,
            progress_every=args.progress_every,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
