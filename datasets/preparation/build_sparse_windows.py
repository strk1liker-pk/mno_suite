"""Generate sparse windows from one continuous, normalized concentration sequence."""
import argparse
from numbers import Integral
from pathlib import Path

import h5py
import numpy as np
from scipy.stats.qmc import Sobol
from tqdm import tqdm

from datasets.paths import DEFAULT_TEMPLATE, sample_path
from datasets.preparation._fields import new_dataset, ordered_keys, source_link, sparse_values

INPUT_H5 = Path("data/fields.h5")
SPARSITY_RATIOS = [0.005, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20]
CONDITIONS = ("les_run_id", "split", "inlet_wind_direction_deg", "friction_velocity_m_s")


def recover_full_sequence(input_h5=None, seq_len=8):
    with h5py.File(INPUT_H5 if input_h5 is None else input_h5, "r") as f:
        keys = ordered_keys(f)
        for key in keys:
            group = f[key]
            if not all(isinstance(group.attrs.get(k), Integral) for k in ("frame_start", "frame_end")):
                raise ValueError(f"{key}: expected integer frame_start and frame_end")
            if not {"full_concentration", "source_mask", "wind_u", "wind_v"}.issubset(group):
                raise ValueError(f"{key}: missing concentration, mask or wind dataset")
            start, end = int(group.attrs["frame_start"]), int(group.attrs["frame_end"])
            shape = group["full_concentration"].shape
            if len(shape) != 3 or not shape[0] or end - start + 1 != shape[0]:
                raise ValueError(f"{key}: inconsistent frame interval")
        first_frame = min(int(f[key].attrs["frame_start"]) for key in keys)
        total_frames = max(int(f[key].attrs["frame_end"]) for key in keys) + 1 - first_frame
        if total_frames < seq_len:
            raise ValueError("The input timeline is shorter than one window")
        if total_frames > sum(f[key]["full_concentration"].shape[0] for key in keys):
            raise ValueError("Missing source frames: input windows cannot cover the full timeline")

        first = f[keys[0]]
        shape = first["full_concentration"].shape
        if len(shape) != 3 or shape[1] != shape[2] or min(shape) < 1:
            raise ValueError("Expected full_concentration [T,H,H]")
        height, width = shape[1:]

        c_seq = np.empty((total_frames, height, width), dtype=np.float32)
        u_seq = np.empty(total_frames, dtype=np.float32)
        v_seq = np.empty(total_frames, dtype=np.float32)
        present = np.zeros(total_frames, dtype=bool)

        source_mask = first["source_mask"][:].astype(np.float32)
        attrs = dict(f.attrs)
        attrs["frame_origin"] = first_frame
        if source_mask.shape != (height, width) or not np.isfinite(source_mask).all():
            raise ValueError("Expected a finite source_mask [H,H]")
        for name in CONDITIONS:
            if name in first.attrs:
                attrs[name] = first.attrs[name]

        for key in keys:
            group = f[key]
            start = int(group.attrs["frame_start"]) - first_frame
            if any(group.attrs.get(name, f.attrs.get(name)) != attrs.get(name) for name in CONDITIONS):
                raise ValueError(f"{key}: expected a single run, condition and split")
            if not np.array_equal(group["source_mask"][:], source_mask):
                raise ValueError(f"{key}: expected a fixed source mask")

            c = group["full_concentration"][:].astype(np.float32)
            u = group["wind_u"][:].astype(np.float32)
            v = group["wind_v"][:].astype(np.float32)

            steps = c.shape[0]
            section = slice(start, start + steps)
            shared = present[section]
            for target, values in ((c_seq, c), (u_seq, u), (v_seq, v)):
                if values.shape != target[section].shape or not np.isfinite(values).all():
                    raise ValueError(f"{key}: unexpected field shape or nonfinite input")
                if not np.array_equal(target[section][shared], values[shared]):
                    raise ValueError(f"{key}: conflicting data for shared frames")
                target[section] = values
            present[section] = True
        if not present.all():
            missing = np.flatnonzero(~present) + first_frame
            raise ValueError(f"Missing source frames: {missing[:10].tolist()}")

    return c_seq, u_seq, v_seq, source_mask, attrs


def make_sensor_coords(num_sensors, seed, grid_size):
    if not 1 <= num_sensors <= grid_size ** 2:
        raise ValueError(f"Invalid sensor count {num_sensors} for grid size {grid_size}")
    rng = np.random.default_rng(seed)

    m = int(np.ceil(np.log2(max(num_sensors * 2, 2))))
    sampler = Sobol(d=2, scramble=True, seed=seed)
    points = sampler.random_base2(m=m)

    xs = np.floor(points[:, 0] * grid_size).astype(np.int32)
    ys = np.floor(points[:, 1] * grid_size).astype(np.int32)

    xs = np.clip(xs, 0, grid_size - 1)
    ys = np.clip(ys, 0, grid_size - 1)

    coords = np.column_stack([xs, ys])
    coords = np.unique(coords, axis=0)
    rng.shuffle(coords)

    if len(coords) < num_sensors:
        # Discretized Sobol points can collide on non-power-of-two grids.
        unused = np.setdiff1d(np.arange(grid_size ** 2), coords[:, 1] * grid_size + coords[:, 0])
        ids = rng.choice(unused, num_sensors - len(coords), replace=False)
        coords = np.vstack((coords, np.column_stack((ids % grid_size, ids // grid_size))))
        rng.shuffle(coords)

    return coords[:num_sensors].astype(np.int32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=INPUT_H5)
    parser.add_argument("--outdir", type=Path, default=Path("data"))
    parser.add_argument("--data-template", default=DEFAULT_TEMPLATE)
    parser.add_argument("--ratios", type=float, nargs="+", default=SPARSITY_RATIOS,
                        help="Sampling fractions in (0,1], for example 0.01 0.05")
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--masks-per-window", type=int, default=20)
    parser.add_argument("--noise-rel", type=float, default=0.02)
    parser.add_argument("--noise-abs", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.seq_len, args.stride, args.masks_per_window) <= 0 or args.seed < 0:
        parser.error("Window length, stride and mask count must be positive; seed must be nonnegative")
    if not all(0 < r <= 1 for r in args.ratios):
        parser.error("Sampling fractions must be in (0,1]")

    c_seq, u_seq, v_seq, source_mask, attrs = recover_full_sequence(args.data_root, args.seq_len)
    grid_size = c_seq.shape[1]
    starts = range(0, len(c_seq) - args.seq_len + 1, args.stride)
    paths = [sample_path(args.outdir, f"{r * 100:g}pct", args.data_template, grid_size=grid_size)
             for r in args.ratios]
    if len(set(p.resolve() for p in paths)) != len(paths):
        parser.error("Each sampling ratio must map to a different output file.")
    for path in paths:
        if path.exists():
            raise FileExistsError(f"Choose a new output path: {path}")
    for ratio, output_h5 in zip(args.ratios, paths):
        num_sensors = round(grid_size ** 2 * ratio)
        total_samples = len(starts) * args.masks_per_window
        with new_dataset(output_h5) as f:
            for key, value in attrs.items():
                f.attrs[key] = value

            f.attrs["total_samples"] = total_samples
            f.attrs["seq_len"] = args.seq_len
            f.attrs["window_stride"] = args.stride
            f.attrs["num_sparse_sensors"] = num_sensors
            f.attrs["sparsity_ratio"] = float(ratio)
            f.attrs["sparsity_ratio_percent"] = float(ratio * 100.0)
            f.attrs["masks_per_window"] = args.masks_per_window
            f.attrs["source_dataset"] = source_link(args.data_root, output_h5)
            f.attrs["layout_family"] = "sobol"
            f.attrs["layout_fixed_across_samples"] = False
            f.attrs["seed"] = args.seed
            f.attrs["noise_rel"] = args.noise_rel
            f.attrs["noise_abs"] = args.noise_abs

            sample_idx = 0
            for start in tqdm(starts, desc=f"Packing {output_h5.name}"):
                end = start + args.seq_len
                c_window = c_seq[start:end]
                u_window = u_seq[start:end]
                v_window = v_seq[start:end]

                for mask_id in range(args.masks_per_window):
                    seed = args.seed + start * max(1000, args.masks_per_window) + mask_id
                    sensor_coords = make_sensor_coords(num_sensors, seed, grid_size)
                    values = sparse_values(c_window, sensor_coords, seed, args.noise_rel, args.noise_abs)

                    group = f.create_group(f"Sample_{sample_idx:05d}")
                    for name in CONDITIONS:
                        if name in attrs:
                            group.attrs[name] = attrs[name]
                    group.attrs["frame_start"] = int(attrs["frame_origin"] + start)
                    group.attrs["frame_end"] = int(attrs["frame_origin"] + end - 1)
                    group.attrs["mask_id"] = int(mask_id)

                    group.create_dataset("full_concentration", data=c_window.astype(np.float32), compression="gzip")
                    group.create_dataset("sparse_values", data=values, compression="gzip")
                    group.create_dataset("sparse_coords", data=sensor_coords.astype(np.int32), compression="gzip")
                    group.create_dataset("wind_u", data=u_window.astype(np.float32), compression="gzip")
                    group.create_dataset("wind_v", data=v_window.astype(np.float32), compression="gzip")
                    group.create_dataset("source_mask", data=source_mask.astype(np.float32), compression="gzip")

                    sample_idx += 1

        print("[Saved]", output_h5)


if __name__ == "__main__":
    main()
