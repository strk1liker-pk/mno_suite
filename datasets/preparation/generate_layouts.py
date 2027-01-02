from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np

from datasets.gas import validate_record
from datasets.preparation._fields import new_dataset, ordered_keys, source_link, sparse_values

DEFAULT_SOURCE = Path("data/sample_1pct.h5")
DEFAULT_OUTDIR = Path("data/layouts")


def parse_seeds(text: str) -> list[int]:
    seeds = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not seeds or min(seeds) < 0 or len(seeds) != len(set(seeds)):
        raise ValueError("Provide distinct nonnegative layout seeds.")
    return seeds


def random_layout(grid_size: int, count: int, seed: int) -> np.ndarray:
    if not 0 < count <= grid_size * grid_size:
        raise ValueError("Invalid sensor count for random layout.")
    rng = np.random.default_rng(seed)
    flat = np.sort(rng.choice(grid_size * grid_size, size=count, replace=False))
    ys, xs = np.divmod(flat, grid_size)
    return np.column_stack([xs, ys]).astype(np.int32)


def sobol_layout(grid_size: int, count: int, seed: int) -> np.ndarray:
    from scipy.stats import qmc

    if not 0 < count <= grid_size * grid_size:
        raise ValueError("Invalid sensor count for Sobol layout.")
    # Generate a power-of-two batch, retaining unique discretized points.
    exponent = int(np.ceil(np.log2(grid_size * grid_size)))
    points = qmc.Sobol(d=2, scramble=True, seed=seed).random_base2(exponent)
    coords = np.floor(points * grid_size).astype(np.int32)
    _, indices = np.unique(coords, axis=0, return_index=True)
    selected = coords[np.sort(indices)[:count]]
    if len(selected) != count:
        raise ValueError("Sobol discretization did not yield enough unique points.")
    return selected


def linear_layout(
    grid_size: int,
    count: int,
    seed: int,
    axis: str,
    num_lines: int,
) -> np.ndarray:
    if axis not in {"horizontal", "vertical"} or not 0 < num_lines <= grid_size:
        raise ValueError("Check the line orientation and number of lines.")
    if not 0 < count <= grid_size * num_lines:
        raise ValueError(f"Cannot place {count} sensors; increase --linear-lines.")
    rng = np.random.default_rng(seed)
    offsets = np.sort(rng.choice(grid_size, size=num_lines, replace=False))
    base, remainder = divmod(count, num_lines)
    coords: list[tuple[int, int]] = []
    for line_index, offset in enumerate(offsets):
        line_count = base + (1 if line_index < remainder else 0)
        along = np.rint(np.linspace(0, grid_size - 1, line_count)).astype(np.int32)
        if np.unique(along).size != line_count:
            raise RuntimeError("Duplicate sensor positions; increase --linear-lines.")
        if axis == "horizontal":
            coords.extend((int(value), int(offset)) for value in along)
        else:
            coords.extend((int(offset), int(value)) for value in along)
    return np.asarray(coords, dtype=np.int32)


def copy_attributes(source: h5py.AttributeManager, target: h5py.AttributeManager) -> None:
    for key, value in source.items():
        target[key] = value


def build_layout_file(
    source_path: Path,
    output_path: Path,
    family: str,
    layout_seed: int,
    linear_axis: str,
    linear_lines: int,
    noise_rel: float,
    noise_abs: float,
) -> None:
    relative_source = source_link(source_path, output_path)

    with h5py.File(source_path, "r") as source:
        keys = ordered_keys(source)
        first = source[keys[0]]
        time_steps, grid_h = validate_record(first, None)
        sensor_count = first["sparse_coords"].shape[0]
        if int(source.attrs.get("num_sparse_sensors", sensor_count)) != sensor_count:
            raise ValueError("Inconsistent source sensor count.")
        if family == "sobol":
            coords = sobol_layout(grid_h, sensor_count, layout_seed)
        elif family == "random":
            coords = random_layout(grid_h, sensor_count, layout_seed)
        elif family == "linear":
            coords = linear_layout(grid_h, sensor_count, layout_seed, linear_axis, linear_lines)
        else:
            raise ValueError(f"Unknown layout: {family}")

        with new_dataset(output_path) as target:
            copy_attributes(source.attrs, target.attrs)
            target.attrs["layout_family"] = family
            target.attrs["layout_seed"] = int(layout_seed)
            target.attrs["layout_fixed_across_samples"] = True
            target.attrs["num_sparse_sensors"] = int(sensor_count)
            target.attrs["source_dataset"] = relative_source
            target.attrs["noise_rel"] = float(noise_rel)
            target.attrs["noise_abs"] = float(noise_abs)
            if family == "linear":
                target.attrs["linear_axis"] = linear_axis
                target.attrs["linear_lines"] = int(linear_lines)
            else:
                for attr in ("linear_axis", "linear_lines"):
                    if attr in target.attrs:
                        del target.attrs[attr]

            for index, key in enumerate(keys):
                source_group = source[key]
                validate_record(source_group, grid_h)
                if source_group["sparse_coords"].shape[0] != sensor_count:
                    raise ValueError(f"{key}: inconsistent source sensor count")
                target_group = target.create_group(key)
                copy_attributes(source_group.attrs, target_group.attrs)
                target_group.attrs["layout_family"] = family
                target_group.attrs["layout_seed"] = int(layout_seed)
                full = source_group["full_concentration"][:].astype(np.float32)
                values = sparse_values(
                    full,
                    coords,
                    seed=layout_seed * 1_000_003 + index,
                    noise_rel=noise_rel,
                    noise_abs=noise_abs,
                )
                target_group.create_dataset("sparse_coords", data=coords, compression="gzip")
                target_group.create_dataset("sparse_values", data=values, compression="gzip")
                for dataset_name in ("full_concentration", "wind_u", "wind_v", "source_mask"):
                    target_group[dataset_name] = h5py.ExternalLink(
                        relative_source,
                        f"/{key}/{dataset_name}",
                    )
                if (index + 1) % 500 == 0 or index + 1 == len(keys):
                    print(
                        f"[Build] {family}/seed={layout_seed} {index + 1}/{len(keys)}",
                        flush=True,
                    )

    print(
        f"[Saved] {output_path} | family={family} seed={layout_seed} "
        f"sensors={sensor_count} grid={grid_h}x{grid_h} T={time_steps}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Derive fixed sensor layouts from structured windows.")
    parser.add_argument("--data-root", "--source", dest="source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--families", nargs="+", choices=["sobol", "random", "linear"], default=["random", "linear"])
    parser.add_argument("--seeds", default="101,202,303,404,505")
    parser.add_argument("--linear-axis", choices=["horizontal", "vertical"], default="horizontal")
    parser.add_argument("--linear-lines", type=int, default=2)
    parser.add_argument(
        "--noise-rel",
        type=float,
        default=0.0,
        help="Relative observation noise. Keep at 0 for layout-only generalization.",
    )
    parser.add_argument(
        "--noise-abs",
        type=float,
        default=0.0,
        help="Absolute observation noise. Keep at 0 for layout-only generalization.",
    )
    args = parser.parse_args()

    if not args.source.is_file():
        raise FileNotFoundError(f"Source file not found: {args.source}")

    seeds = parse_seeds(args.seeds)
    print(
        f"[Plan] source={args.source} families={args.families} seeds={seeds} "
        f"linear={args.linear_axis}/{args.linear_lines} lines",
        flush=True,
    )
    for family in args.families:
        for seed in seeds:
            output_path = args.outdir / f"layout_{family}_seed{seed}.h5"
            build_layout_file(
                source_path=args.source,
                output_path=output_path,
                family=family,
                layout_seed=seed,
                linear_axis=args.linear_axis,
                linear_lines=args.linear_lines,
                noise_rel=args.noise_rel,
                noise_abs=args.noise_abs,
            )


if __name__ == "__main__":
    main()
