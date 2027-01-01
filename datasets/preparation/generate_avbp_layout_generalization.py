from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np


DEFAULT_SOURCE = Path(
    "data/avbp_structured_dataset_128_sparse_1pct.h5"
)
DEFAULT_OUTDIR = Path("runs_avbp/lift_generalization/layout_datasets")


def parse_seeds(text: str) -> list[int]:
    seeds = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not seeds:
        raise ValueError("至少需要一个布局随机种子。")
    if len(seeds) != len(set(seeds)):
        raise ValueError("布局随机种子不能重复。")
    return seeds


def sample_keys(reader: h5py.File) -> list[str]:
    keys = [key for key in reader.keys() if key.startswith("Sample_")]
    return sorted(keys, key=lambda key: int(key.rsplit("_", 1)[1]))


def random_layout(grid_size: int, count: int, seed: int) -> np.ndarray:
    if count > grid_size * grid_size:
        raise ValueError(f"传感器数{count}超过网格点数{grid_size * grid_size}。")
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
    if num_lines <= 0:
        raise ValueError("linear-lines必须为正整数。")
    if count > grid_size * num_lines:
        raise ValueError(
            f"{count}个传感器无法无重复地放在{num_lines}条长度为{grid_size}的测线上；"
            "请增加--linear-lines。"
        )
    rng = np.random.default_rng(seed)
    offsets = np.sort(rng.choice(grid_size, size=num_lines, replace=False))
    base, remainder = divmod(count, num_lines)
    coords: list[tuple[int, int]] = []
    for line_index, offset in enumerate(offsets):
        line_count = base + (1 if line_index < remainder else 0)
        along = np.rint(np.linspace(0, grid_size - 1, line_count)).astype(np.int32)
        if np.unique(along).size != line_count:
            raise RuntimeError("线性布局产生重复网格点，请增加测线数量。")
        if axis == "horizontal":
            coords.extend((int(value), int(offset)) for value in along)
        else:
            coords.extend((int(offset), int(value)) for value in along)
    return np.asarray(coords, dtype=np.int32)


def sparse_values(
    full_concentration: np.ndarray,
    coords: np.ndarray,
    seed: int,
    noise_rel: float,
    noise_abs: float,
) -> np.ndarray:
    xs = coords[:, 0]
    ys = coords[:, 1]
    values = full_concentration[:, ys, xs].astype(np.float32)
    if noise_rel > 0 or noise_abs > 0:
        rng = np.random.default_rng(seed)
        noise_std = noise_rel * values + noise_abs
        values = values + rng.normal(0.0, noise_std, size=values.shape)
    return np.clip(values, 0.0, 1.0).astype(np.float32)[..., None]


def copy_attributes(source: h5py.AttributeManager, target: h5py.AttributeManager) -> None:
    for key, value in source.items():
        target[key] = value


def layout_output_matches(
    output_path: Path,
    source_path: Path,
    family: str,
    layout_seed: int,
    linear_axis: str,
    linear_lines: int,
    noise_rel: float,
    noise_abs: float,
) -> bool:
    """Return whether an existing layout file matches the requested protocol."""
    try:
        with h5py.File(output_path, "r") as reader:
            if str(reader.attrs.get("layout_family", "")) != family:
                return False
            if int(reader.attrs.get("layout_seed", -1)) != int(layout_seed):
                return False
            if not np.isclose(float(reader.attrs.get("noise_rel", np.nan)), float(noise_rel)):
                return False
            if not np.isclose(float(reader.attrs.get("noise_abs", np.nan)), float(noise_abs)):
                return False
            recorded_source = Path(str(reader.attrs.get("source_dataset", ""))).resolve()
            if recorded_source != source_path.resolve():
                return False
            if family == "linear":
                if str(reader.attrs.get("linear_axis", "")) != linear_axis:
                    return False
                if int(reader.attrs.get("linear_lines", -1)) != int(linear_lines):
                    return False
            keys = sample_keys(reader)
            if not keys:
                return False
            first = reader[keys[0]]
            return "sparse_coords" in first and "sparse_values" in first
    except (OSError, TypeError, ValueError):
        return False


def build_layout_file(
    source_path: Path,
    output_path: Path,
    family: str,
    layout_seed: int,
    linear_axis: str,
    linear_lines: int,
    noise_rel: float,
    noise_abs: float,
    overwrite: bool,
) -> None:
    source_absolute = source_path.resolve()
    if output_path.exists() and not overwrite:
        if layout_output_matches(
            output_path,
            source_absolute,
            family,
            layout_seed,
            linear_axis,
            linear_lines,
            noise_rel,
            noise_abs,
        ):
            print(f"[SKIP] 已存在且配置一致: {output_path}", flush=True)
            return
        print(f"[REBUILD] 已有文件与请求配置不一致: {output_path}", flush=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(source_absolute, "r") as source:
        keys = sample_keys(source)
        if not keys:
            raise ValueError(f"源H5没有Sample_*组: {source_absolute}")
        first = source[keys[0]]
        time_steps, grid_h, grid_w = first["full_concentration"].shape
        if grid_h != grid_w:
            raise ValueError(f"当前布局生成器仅支持方形网格，得到{grid_h}x{grid_w}。")
        sensor_count = int(source.attrs.get("num_sparse_sensors", first["sparse_coords"].shape[0]))
        if family == "sobol":
            coords = sobol_layout(grid_h, sensor_count, layout_seed)
        elif family == "random":
            coords = random_layout(grid_h, sensor_count, layout_seed)
        elif family == "linear":
            coords = linear_layout(grid_h, sensor_count, layout_seed, linear_axis, linear_lines)
        else:
            raise ValueError(f"未知布局类型: {family}")

        with h5py.File(output_path, "w") as target:
            copy_attributes(source.attrs, target.attrs)
            target.attrs["layout_family"] = family
            target.attrs["layout_seed"] = int(layout_seed)
            target.attrs["layout_fixed_across_samples"] = True
            target.attrs["num_sparse_sensors"] = int(sensor_count)
            target.attrs["source_dataset"] = str(source_absolute)
            target.attrs["noise_rel"] = float(noise_rel)
            target.attrs["noise_abs"] = float(noise_abs)
            if family == "linear":
                target.attrs["linear_axis"] = linear_axis
                target.attrs["linear_lines"] = int(linear_lines)

            for index, key in enumerate(keys):
                source_group = source[key]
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
                    if dataset_name not in source_group:
                        raise KeyError(f"{key}缺少{dataset_name}")
                    target_group[dataset_name] = h5py.ExternalLink(
                        str(source_absolute),
                        f"/{key}/{dataset_name}",
                    )
                if (index + 1) % 500 == 0 or index + 1 == len(keys):
                    print(
                        f"[Build] {family}/seed={layout_seed} {index + 1}/{len(keys)}",
                        flush=True,
                    )

    print(
        f"[Saved] {output_path} | family={family} seed={layout_seed} "
        f"sensors={sensor_count} grid={grid_h}x{grid_w} T={time_steps}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="生成LIFT跨传感器布局泛化测试H5。")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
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
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not args.source.is_file():
        raise FileNotFoundError(f"源H5不存在: {args.source}")
    if args.noise_rel < 0 or args.noise_abs < 0:
        raise ValueError("噪声幅度不能为负数。")

    seeds = parse_seeds(args.seeds)
    print(
        f"[Plan] source={args.source} families={args.families} seeds={seeds} "
        f"linear={args.linear_axis}/{args.linear_lines} lines",
        flush=True,
    )
    for family in args.families:
        for seed in seeds:
            output_path = args.outdir / f"avbp_128_1pct_{family}_seed{seed}.h5"
            build_layout_file(
                source_path=args.source,
                output_path=output_path,
                family=family,
                layout_seed=seed,
                linear_axis=args.linear_axis,
                linear_lines=args.linear_lines,
                noise_rel=args.noise_rel,
                noise_abs=args.noise_abs,
                overwrite=args.overwrite,
            )


if __name__ == "__main__":
    main()
