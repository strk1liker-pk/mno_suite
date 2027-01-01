import os

import h5py
import numpy as np
from scipy.stats.qmc import Sobol
from tqdm import tqdm


INPUT_H5 = "data/avbp_structured_dataset_128_smooth_sigma1p0.h5"
OUTPUT_DIR = "data"

GRID_RES = 128
SEQ_LEN = 8
WINDOW_STRIDE = 1

SPARSITY_RATIOS = [0.005, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20]
MASKS_PER_WINDOW = 20

NOISE_REL = 0.02
NOISE_ABS = 0.005
SEED = 42


def ratio_to_name(ratio):
    percent = ratio * 100.0
    text = f"{percent:g}".replace(".", "p")
    return f"{text}pct"


def ratio_to_sensor_count(ratio):
    return int(round(GRID_RES * GRID_RES * ratio))


def recover_full_sequence():
    with h5py.File(INPUT_H5, "r") as f:
        keys = sorted(k for k in f.keys() if k.startswith("Sample_"))
        if not keys:
            raise RuntimeError("输入 H5 里没有 Sample_XXXXX。")

        first_frame = min(int(f[key].attrs["frame_start"]) for key in keys)
        total_frames = max(int(f[key].attrs["frame_end"]) for key in keys) + 1 - first_frame
        if total_frames < SEQ_LEN:
            raise ValueError("The input timeline is shorter than one window")

        first = f[keys[0]]
        height, width = first["full_concentration"].shape[1:]

        c_seq = np.empty((total_frames, height, width), dtype=np.float32)
        u_seq = np.empty(total_frames, dtype=np.float32)
        v_seq = np.empty(total_frames, dtype=np.float32)
        present = np.zeros(total_frames, dtype=bool)

        source_mask = first["source_mask"][:].astype(np.float32)
        attrs = dict(f.attrs)
        attrs["frame_origin"] = first_frame
        run_id = first.attrs.get("les_run_id", f.attrs.get("les_run_id"))
        if run_id is not None:
            attrs["les_run_id"] = run_id

        for key in keys:
            group = f[key]
            start = int(group.attrs["frame_start"]) - first_frame
            if group.attrs.get("les_run_id", f.attrs.get("les_run_id")) != run_id or not np.array_equal(group["source_mask"][:], source_mask):
                raise ValueError(f"{key}: expected one LES timeline with a fixed source mask")

            c = group["full_concentration"][:].astype(np.float32)
            u = group["wind_u"][:].astype(np.float32)
            v = group["wind_v"][:].astype(np.float32)

            steps = c.shape[0]
            if int(group.attrs["frame_end"]) != first_frame + start + steps - 1:
                raise ValueError(f"{key}: inconsistent frame interval")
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


def make_sensor_coords(num_sensors, seed):
    rng = np.random.default_rng(seed)

    m = int(np.ceil(np.log2(max(num_sensors * 2, 2))))
    sampler = Sobol(d=2, scramble=True, seed=seed)
    points = sampler.random_base2(m=m)

    xs = np.floor(points[:, 0] * GRID_RES).astype(np.int32)
    ys = np.floor(points[:, 1] * GRID_RES).astype(np.int32)

    xs = np.clip(xs, 0, GRID_RES - 1)
    ys = np.clip(ys, 0, GRID_RES - 1)

    coords = np.column_stack([xs, ys])
    coords = np.unique(coords, axis=0)
    rng.shuffle(coords)

    while coords.shape[0] < num_sensors:
        extra = np.array(
            [[rng.integers(0, GRID_RES), rng.integers(0, GRID_RES)]],
            dtype=np.int32,
        )
        coords = np.unique(np.vstack([coords, extra]), axis=0)
        rng.shuffle(coords)

    return coords[:num_sensors].astype(np.int32)


def make_sparse_values(c_window, sensor_coords, seed):
    rng = np.random.default_rng(seed)

    xs = sensor_coords[:, 0]
    ys = sensor_coords[:, 1]
    values = c_window[:, ys, xs].astype(np.float32)

    noise_std = NOISE_REL * values + NOISE_ABS
    values = values + rng.normal(0.0, noise_std, size=values.shape)
    values = np.clip(values, 0.0, 1.0).astype(np.float32)

    return values[..., None]


def main():
    c_seq, u_seq, v_seq, source_mask, attrs = recover_full_sequence()

    total_frames = c_seq.shape[0]
    starts = list(range(0, total_frames - SEQ_LEN + 1, WINDOW_STRIDE))

    print("输入:", INPUT_H5)
    print("输出目录:", OUTPUT_DIR)
    print("恢复总帧数:", total_frames)
    print("时间窗口数:", len(starts))
    print("每个窗口传感器布局数:", MASKS_PER_WINDOW)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for ratio in SPARSITY_RATIOS:
        num_sensors = ratio_to_sensor_count(ratio)
        ratio_name = ratio_to_name(ratio)
        output_h5 = os.path.join(
            OUTPUT_DIR,
            f"avbp_structured_dataset_128_sparse_{ratio_name}.h5",
        )

        total_samples = len(starts) * MASKS_PER_WINDOW
        print("\n==========")
        print("稀疏率:", ratio_name)
        print("传感器数:", num_sensors)
        print("输出:", output_h5)
        print("最终样本数:", total_samples)

        with h5py.File(output_h5, "x") as f:
            for key, value in attrs.items():
                f.attrs[key] = value

            f.attrs["total_samples"] = total_samples
            f.attrs["seq_len"] = SEQ_LEN
            f.attrs["window_stride"] = WINDOW_STRIDE
            f.attrs["num_sparse_sensors"] = num_sensors
            f.attrs["sparsity_ratio"] = float(ratio)
            f.attrs["sparsity_ratio_percent"] = float(ratio * 100.0)
            f.attrs["masks_per_window"] = MASKS_PER_WINDOW
            f.attrs["source_dataset"] = INPUT_H5
            f.attrs["target_type"] = attrs.get("target_type", "spatial_gaussian_filtered_concentration")

            sample_idx = 0
            for start in tqdm(starts, desc=f"打包 {ratio_name}"):
                end = start + SEQ_LEN
                c_window = c_seq[start:end]
                u_window = u_seq[start:end]
                v_window = v_seq[start:end]

                for mask_id in range(MASKS_PER_WINDOW):
                    seed = SEED + start * 1000 + mask_id

                    sensor_coords = make_sensor_coords(num_sensors, seed)
                    sparse_values = make_sparse_values(c_window, sensor_coords, seed)

                    group = f.create_group(f"Sample_{sample_idx:05d}")
                    if "les_run_id" in attrs:
                        group.attrs["les_run_id"] = attrs["les_run_id"]
                    group.attrs["frame_start"] = int(attrs["frame_origin"] + start)
                    group.attrs["frame_end"] = int(attrs["frame_origin"] + end - 1)
                    group.attrs["mask_id"] = int(mask_id)

                    group.create_dataset("full_concentration", data=c_window.astype(np.float32), compression="gzip")
                    group.create_dataset("sparse_values", data=sparse_values.astype(np.float32), compression="gzip")
                    group.create_dataset("sparse_coords", data=sensor_coords.astype(np.int32), compression="gzip")
                    group.create_dataset("wind_u", data=u_window.astype(np.float32), compression="gzip")
                    group.create_dataset("wind_v", data=v_window.astype(np.float32), compression="gzip")
                    group.create_dataset("source_mask", data=source_mask.astype(np.float32), compression="gzip")

                    sample_idx += 1

        print("写入完成:", output_h5)


if __name__ == "__main__":
    main()
