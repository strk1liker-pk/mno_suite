# datasets/preparation/generate_masked_dataset.py
"""
重新生成带有“避源观测”策略的气体数据集。

核心改动：
  * 基于 RL 全场数据 (gas_data_RL_*.h5)，读取浓度与风场网格。
  * 按 data_producer.py 的方式做归一化：浓度取对数后：(log(c+1e-4) - mu_c) / std_c；
    风场除以摩擦速度再减均值、除以标准差。
  * 传感器 mask 会避开源点（浓度最大像素）一定半径，并在半径外做 Poisson + 轨迹混合采样。
  * 输出结构与 gas_data_small.h5 相同：Sample_XXXXX/input、output、obs_pos、obs_val、obs_mask。

用法示例：
    python datasets/preparation/generate_masked_dataset.py \\
        --input ../data/gas_data_RL_128.h5 \\
        --output ../data/gas_data_masked_128.h5 \\
        --friction ../data/input_parameters.h5 \\
        --grid-size 128 --mask-ratio 0.02 --source-radius 30
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np
from tqdm import tqdm


def apply_transform_scalar(field: np.ndarray, transform: str) -> np.ndarray:
    if transform == "identity":
        return field
    if transform == "rot90_cw":
        return np.rot90(field, k=-1)
    if transform == "rot90_ccw":
        return np.rot90(field, k=1)
    if transform == "flip_lr":
        return np.fliplr(field)
    raise ValueError(f"未知的变换类型: {transform}")


def transform_vector(u: np.ndarray, v: np.ndarray, transform: str) -> tuple[np.ndarray, np.ndarray]:
    if transform == "identity":
        return u, v
    if transform == "rot90_cw":
        return np.rot90(v, k=-1), np.rot90(-u, k=-1)
    if transform == "rot90_ccw":
        return np.rot90(-v, k=1), np.rot90(u, k=1)
    if transform == "flip_lr":
        return -np.fliplr(u), np.fliplr(v)
    raise ValueError(f"未知的变换类型: {transform}")


def _load_rl_fields(
    input_path: Path,
    friction_path: Path | None,
) -> dict[str, np.ndarray]:
    if not input_path.exists():
        raise FileNotFoundError(f"输入 H5 文件不存在: {input_path}")
    with h5py.File(str(input_path), "r") as f:
        data = {
            "concentration": np.asarray(f["concentration_grid"], dtype=np.float32),
            "u_wind": np.asarray(f["u_wind_grid"], dtype=np.float32),
            "v_wind": np.asarray(f["v_wind_grid"], dtype=np.float32),
            "grid_X": np.asarray(f["grid_X"], dtype=np.float32),
            "grid_Y": np.asarray(f["grid_Y"], dtype=np.float32),
            "out_mu": np.asarray(f.attrs.get("out_mu", [0.0, 0.0, 0.0]), dtype=np.float32),
            "out_std": np.asarray(f.attrs.get("out_std", [1.0, 1.0, 1.0]), dtype=np.float32),
        }
    candidates: list[Path] = []
    if friction_path is not None:
        candidates.append(friction_path)
    candidates.append(input_path.parent / "input_parameters.h5")
    candidates.append(input_path.parent.parent / "input_parameters.h5")
    friction = None
    for cand in candidates:
        if cand.exists():
            with h5py.File(str(cand), "r") as f:
                if "friction_velocity" in f:
                    friction = np.asarray(f["friction_velocity"][:], dtype=np.float32)
                    break
    if friction is None:
        raise FileNotFoundError(
            f"未找到包含 friction_velocity 的 input_parameters.h5，尝试位置：{', '.join(str(p) for p in candidates)}"
        )
    data["friction_velocity"] = friction
    return data


def _normalise_fields(raw: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    conc = raw["concentration"]
    u_wind = raw["u_wind"]
    v_wind = raw["v_wind"]
    mu_c, mu_u, mu_v = [float(v) for v in raw["out_mu"]]
    std_c, std_u, std_v = [float(max(1e-6, v)) for v in raw["out_std"]]

    fv = raw["friction_velocity"]
    if fv.shape[0] != conc.shape[0]:
        raise ValueError(
            f"摩擦速度数量 {fv.shape[0]} 与样本数 {conc.shape[0]} 不一致，请检查输入。"
        )

    eps = 1e-4
    log_c = np.log(np.clip(conc, 0.0, None) + eps)
    c_norm = (log_c - mu_c) / std_c

    fv = np.clip(fv[:, None, None], 1e-4, None)
    u_scaled = u_wind / fv
    v_scaled = v_wind / fv
    u_norm = (u_scaled - mu_u) / std_u
    v_norm = (v_scaled - mu_v) / std_v
    return {
        "c_norm": c_norm.astype(np.float32),
        "u_norm": u_norm.astype(np.float32),
        "v_norm": v_norm.astype(np.float32),
        "grid_X": raw["grid_X"],
        "grid_Y": raw["grid_Y"],
        "mu": np.array([mu_c, mu_u, mu_v], dtype=np.float32),
        "std": np.array([std_c, std_u, std_v], dtype=np.float32),
        "orig_conc": conc.astype(np.float32),
    }


def mask_tile_poisson(H: int, W: int, ratio: float, tile: int, rng: np.random.Generator) -> np.ndarray:
    mask = np.zeros((H, W), dtype=np.uint8)
    prob = ratio * tile * tile
    for i in range(0, H, tile):
        for j in range(0, W, tile):
            if rng.random() < prob:
                r = rng.integers(i, min(i + tile, H))
                c = rng.integers(j, min(j + tile, W))
                mask[r, c] = 1
    need = int(ratio * H * W) - int(mask.sum())
    if need > 0:
        ys, xs = np.where(mask == 0)
        if len(xs) > 0:
            sel = rng.choice(len(xs), size=min(need, len(xs)), replace=False)
            mask[ys[sel], xs[sel]] = 1
    return mask


def dilate_neighborhood(mask: np.ndarray, prob: float, k: int, rng: np.random.Generator) -> np.ndarray:
    H, W = mask.shape
    out = mask.copy()
    idx = np.argwhere(mask > 0)
    for (r, c) in idx:
        if rng.random() < prob:
            r0 = max(0, r - k // 2)
            r1 = min(H, r + k // 2 + 1)
            c0 = max(0, c - k // 2)
            c1 = min(W, c + k // 2 + 1)
            out[r0:r1, c0:c1] = 1
    return out


def mask_trajectories(
    H: int,
    W: int,
    n_paths: int,
    steps: int,
    step_pix: float,
    rng: np.random.Generator,
) -> np.ndarray:
    mask = np.zeros((H, W), dtype=np.uint8)
    for _ in range(n_paths):
        y = float(rng.uniform(0, H - 1))
        x = float(rng.uniform(0, W - 1))
        theta = float(rng.uniform(0, 2.0 * math.pi))
        for _ in range(steps):
            rr = int(round(y))
            cc = int(round(x))
            if 0 <= rr < H and 0 <= cc < W:
                mask[rr, cc] = 1
            theta += rng.normal(0.0, 0.2)
            y += step_pix * math.sin(theta)
            x += step_pix * math.cos(theta)
            if not (0 <= y < H and 0 <= x < W):
                theta += math.pi
                y = float(np.clip(y, 0, H - 1))
                x = float(np.clip(x, 0, W - 1))
    return mask


def make_mask_mix(
    H: int,
    W: int,
    target_ratio: float,
    rng: np.random.Generator,
) -> np.ndarray:
    mask = mask_tile_poisson(H, W, ratio=target_ratio * 0.85, tile=16, rng=rng)
    mask = dilate_neighborhood(mask, prob=0.15, k=3, rng=rng)
    mask = np.clip(mask + mask_trajectories(H, W, n_paths=1, steps=200, step_pix=2.0, rng=rng), 0, 1)
    want = int(target_ratio * H * W)
    idx = np.argwhere(mask > 0)
    if idx.shape[0] > int(1.05 * want):
        keep = rng.choice(idx.shape[0], size=int(1.05 * want), replace=False)
        mask[...] = 0
        mask[idx[keep, 0], idx[keep, 1]] = 1
    elif idx.shape[0] < int(0.95 * want):
        y0, x0 = np.where(mask == 0)
        if len(x0) > 0:
            add = rng.choice(len(x0), size=int(0.95 * want) - idx.shape[0], replace=False)
            mask[y0[add], x0[add]] = 1
    return mask.astype(np.uint8)


def enforce_source_clearance(
    mask: np.ndarray,
    source_xy: tuple[int, int],
    radius: float,
) -> np.ndarray:
    H, W = mask.shape
    src_y, src_x = source_xy
    yy, xx = np.ogrid[:H, :W]
    dist = np.sqrt((yy - src_y) ** 2 + (xx - src_x) ** 2)
    cleared = mask.copy()
    cleared[dist <= radius] = 0
    return cleared


def sample_mask_with_clearance(
    H: int,
    W: int,
    target_ratio: float,
    source_xy: tuple[int, int],
    radius: float,
    rng: np.random.Generator,
    min_points: int,
    max_attempts: int = 32,
) -> np.ndarray:
    for attempt in range(max_attempts):
        mask = make_mask_mix(H, W, target_ratio=target_ratio, rng=rng)
        mask = enforce_source_clearance(mask, source_xy, radius)
        if mask.sum() >= min_points:
            return mask
    yy, xx = np.ogrid[:H, :W]
    dist = np.sqrt((yy - source_xy[0]) ** 2 + (xx - source_xy[1]) ** 2)
    candidates = np.argwhere(dist > radius)
    if len(candidates) == 0:
        raise RuntimeError("没有可用于观测的像素（source_radius 过大）。")
    take = min(len(candidates), max(min_points, int(target_ratio * H * W)))
    sel = rng.choice(len(candidates), size=take, replace=False)
    mask = np.zeros((H, W), dtype=np.uint8)
    chosen = candidates[sel]
    mask[chosen[:, 0], chosen[:, 1]] = 1
    return mask


def build_observations(
    mask: np.ndarray,
    grid_X: np.ndarray,
    grid_Y: np.ndarray,
    field_c: np.ndarray,
    field_u: np.ndarray,
    field_v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    yy, xx = np.where(mask > 0)
    if len(xx) == 0:
        return (
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )
    x_min, x_max = float(grid_X.min()), float(grid_X.max())
    y_min, y_max = float(grid_Y.min()), float(grid_Y.max())
    pos = np.stack(
        [
            (grid_X[yy, xx] - x_min) / (x_max - x_min + 1e-12) * 2.0 - 1.0,
            (grid_Y[yy, xx] - y_min) / (y_max - y_min + 1e-12) * 2.0 - 1.0,
        ],
        axis=1,
    ).astype(np.float32)
    val = np.stack(
        [field_c[yy, xx], field_u[yy, xx], field_v[yy, xx]],
        axis=1,
    ).astype(np.float32)
    mask_vec = np.ones((len(xx),), dtype=np.float32)
    return pos, val, mask_vec


def write_sample(
    fout: h5py.File,
    sample_idx: int,
    input_data: np.ndarray,
    target: np.ndarray,
    obs_pos: np.ndarray,
    obs_val: np.ndarray,
    obs_mask: np.ndarray,
) -> None:
    grp = fout.create_group(f"Sample_{sample_idx:05d}")
    grp.create_dataset("input", data=input_data.astype(np.float32), compression="gzip")
    grp.create_dataset("output", data=target.astype(np.float32), compression="gzip")
    grp.create_dataset("obs_pos", data=obs_pos.astype(np.float32), compression="gzip")
    grp.create_dataset("obs_val", data=obs_val.astype(np.float32), compression="gzip")
    grp.create_dataset("obs_mask", data=obs_mask.astype(np.float32), compression="gzip")


def generate_dataset(
    input_path: Path,
    output_path: Path,
    friction_path: Path | None,
    grid_size: int,
    mask_ratio: float,
    source_radius: float,
    masks_per_sample: int,
    min_points: int,
    seed: int,
    shuffle_scenes: bool,
    orientation_augment: bool,
) -> None:
    rng = np.random.default_rng(seed)
    raw = _load_rl_fields(input_path, friction_path)
    normalised = _normalise_fields(raw)

    H, W = normalised["c_norm"].shape[1:]
    if H != grid_size or W != grid_size:
        raise ValueError(f"grid_size={grid_size} 与输入数据尺寸 {(H, W)} 不一致。")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(str(output_path), "w") as fout:
        fout.create_dataset("grid_X", data=normalised["grid_X"])
        fout.create_dataset("grid_Y", data=normalised["grid_Y"])
        fout.attrs["out_mu"] = normalised["mu"]
        fout.attrs["out_std"] = normalised["std"]
        fout.attrs["mask_ratio"] = float(mask_ratio)
        fout.attrs["source_radius"] = float(source_radius)
        fout.attrs["masks_per_sample"] = int(masks_per_sample)
        fout.attrs["shuffle_scenes"] = bool(shuffle_scenes)
        fout.attrs["orientation_augment"] = bool(orientation_augment)

        total = normalised["c_norm"].shape[0]
        order = np.arange(total)
        if shuffle_scenes:
            rng.shuffle(order)

        transform_cycle = ["identity", "rot90_cw", "rot90_ccw", "flip_lr"] if orientation_augment else ["identity"]
        cycle_len = len(transform_cycle)

        sample_counter = 1
        for scene_idx in tqdm(order.tolist(), desc="生成样本"):
            raw_conc = normalised["orig_conc"][scene_idx]
            src_flat = np.argmax(raw_conc)
            src_y = int(src_flat // W)
            src_x = int(src_flat % W)
            field_c = normalised["c_norm"][scene_idx]
            field_u = normalised["u_norm"][scene_idx]
            field_v = normalised["v_norm"][scene_idx]

            for _ in range(masks_per_sample):
                mask = sample_mask_with_clearance(
                    H,
                    W,
                    target_ratio=mask_ratio,
                    source_xy=(src_y, src_x),
                    radius=source_radius,
                    rng=rng,
                    min_points=min_points,
                )
                transform_kind = transform_cycle[(sample_counter - 1) % cycle_len]

                mask_tf = apply_transform_scalar(mask, transform_kind)
                field_c_tf = apply_transform_scalar(field_c, transform_kind)
                field_u_tf, field_v_tf = transform_vector(field_u, field_v, transform_kind)
                grid_x_tf = apply_transform_scalar(normalised["grid_X"], transform_kind)
                grid_y_tf = apply_transform_scalar(normalised["grid_Y"], transform_kind)

                obs_pos, obs_val, obs_mask = build_observations(
                    mask_tf,
                    grid_x_tf,
                    grid_y_tf,
                    field_c_tf,
                    field_u_tf,
                    field_v_tf,
                )
                input_data = np.stack(
                    [
                        mask_tf.astype(np.float32),
                        field_c_tf * mask_tf,
                        field_u_tf * mask_tf,
                        field_v_tf * mask_tf,
                    ],
                    axis=0,
                ).astype(np.float32)
                target = field_c_tf[None, ...].astype(np.float32)
                write_sample(
                    fout,
                    sample_counter,
                    input_data,
                    target,
                    obs_pos,
                    obs_val,
                    obs_mask,
                )
                sample_counter += 1


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成带有避源观测策略的气体数据集。")
    parser.add_argument("--input", type=str, required=True, help="RL 全场数据 H5（含 concentration_grid 等）")
    parser.add_argument("--output", type=str, required=True, help="输出数据集路径 (H5)")
    parser.add_argument(
        "--friction",
        type=str,
        default=None,
        help="可选：input_parameters.h5 路径（若不提供，会在 input 同级/上级寻找）",
    )
    parser.add_argument("--grid-size", type=int, default=128, help="网格尺寸 (128 或 256)")
    parser.add_argument("--mask-ratio", type=float, default=0.02, help="观测掩膜目标密度（占总像素的比例）")
    parser.add_argument("--source-radius", type=float, default=30.0, help="源点周围禁止观测的像素半径")
    parser.add_argument("--masks-per-sample", type=int, default=50, help="每个场景生成多少个掩膜/样本")
    parser.add_argument("--min-points", type=int, default=32, help="允许的最少观测点数量")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--shuffle-scenes", action="store_true", help="生成前随机打乱场景顺序。")
    parser.add_argument("--orientation-augment", action="store_true",
                        help="开启后按 25% 比例轮流输出原始/顺时针90°/逆时针90°/左右镜像版本。")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    input_path = Path(args.input).expanduser()
    output_path = Path(args.output).expanduser()
    friction_path = Path(args.friction).expanduser() if args.friction else None
    generate_dataset(
        input_path=input_path,
        output_path=output_path,
        friction_path=friction_path,
               grid_size=args.grid_size,
        mask_ratio=args.mask_ratio,
        source_radius=args.source_radius,
        masks_per_sample=args.masks_per_sample,
        min_points=args.min_points,
        seed=args.seed,
        shuffle_scenes=args.shuffle_scenes,
        orientation_augment=args.orientation_augment,
    )


if __name__ == "__main__":
    main()
