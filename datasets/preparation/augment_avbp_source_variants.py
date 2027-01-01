import argparse
import math
from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm


DEFAULT_INPUT = "data/avbp_structured_dataset_128_sparse_1pct.h5"
DEFAULT_OUTPUT = "data/source_variant/avbp_structured_dataset_128_sparse_1pct_source_variant.h5"


def parse_variant(text):
    if text == "identity":
        return {"name": text, "kind": "identity"}
    if text == "mirror_x":
        return {"name": text, "kind": "mirror_x"}
    if text == "mirror_y":
        return {"name": text, "kind": "mirror_y"}
    if text.startswith("shift_"):
        _, dx, dy = text.split("_")
        return {"name": text, "kind": "shift", "dx": int(dx), "dy": int(dy)}
    if text.startswith("scale_"):
        scale = float(text.replace("scale_", "").replace("p", "."))
        return {"name": text, "kind": "scale", "scale": scale}
    raise ValueError(f"未知变换: {text}")


def translate_2d(arr, dx, dy):
    out = np.zeros_like(arr)
    h, w = arr.shape

    src_x0 = max(0, -dx)
    src_x1 = min(w, w - dx)
    dst_x0 = max(0, dx)
    dst_x1 = min(w, w + dx)

    src_y0 = max(0, -dy)
    src_y1 = min(h, h - dy)
    dst_y0 = max(0, dy)
    dst_y1 = min(h, h + dy)

    if src_x1 > src_x0 and src_y1 > src_y0:
        out[dst_y0:dst_y1, dst_x0:dst_x1] = arr[src_y0:src_y1, src_x0:src_x1]
    return out


def bilinear_scale_2d(arr, scale):
    h, w = arr.shape
    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0

    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    src_x = (xx - cx) / scale + cx
    src_y = (yy - cy) / scale + cy

    x0 = np.floor(src_x).astype(np.int32)
    y0 = np.floor(src_y).astype(np.int32)
    x1 = x0 + 1
    y1 = y0 + 1

    valid = (x0 >= 0) & (x1 < w) & (y0 >= 0) & (y1 < h)
    x0c = np.clip(x0, 0, w - 1)
    x1c = np.clip(x1, 0, w - 1)
    y0c = np.clip(y0, 0, h - 1)
    y1c = np.clip(y1, 0, h - 1)

    wa = (x1 - src_x) * (y1 - src_y)
    wb = (src_x - x0) * (y1 - src_y)
    wc = (x1 - src_x) * (src_y - y0)
    wd = (src_x - x0) * (src_y - y0)

    out = (
        wa * arr[y0c, x0c]
        + wb * arr[y0c, x1c]
        + wc * arr[y1c, x0c]
        + wd * arr[y1c, x1c]
    )
    out[~valid] = 0.0
    return out.astype(arr.dtype)


def apply_transform_2d(arr, variant, is_mask=False):
    kind = variant["kind"]
    if kind == "identity":
        out = arr.copy()
    elif kind == "mirror_x":
        out = np.flip(arr, axis=1).copy()
    elif kind == "mirror_y":
        out = np.flip(arr, axis=0).copy()
    elif kind == "shift":
        out = translate_2d(arr, variant["dx"], variant["dy"])
    elif kind == "scale":
        out = bilinear_scale_2d(arr, variant["scale"])
    else:
        raise ValueError(f"未知变换类型: {kind}")

    if is_mask:
        return (out > 0.5).astype(np.float32)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def transform_sparse_coords(coords, variant, height, width):
    coords = coords.astype(np.float32).copy()
    x = coords[:, 0]
    y = coords[:, 1]
    kind = variant["kind"]

    if kind == "identity":
        x_new, y_new = x, y
    elif kind == "mirror_x":
        x_new, y_new = (width - 1) - x, y
    elif kind == "mirror_y":
        x_new, y_new = x, (height - 1) - y
    elif kind == "shift":
        x_new, y_new = x + float(variant["dx"]), y + float(variant["dy"])
    elif kind == "scale":
        cx = (width - 1) / 2.0
        cy = (height - 1) / 2.0
        scale = float(variant["scale"])
        x_new = (x - cx) * scale + cx
        y_new = (y - cy) * scale + cy
    else:
        raise ValueError(f"未知变换类型: {kind}")

    x_round = np.rint(x_new).astype(np.int32)
    y_round = np.rint(y_new).astype(np.int32)
    valid = (x_round >= 0) & (x_round < width) & (y_round >= 0) & (y_round < height)
    transformed = np.column_stack([x_round[valid], y_round[valid]]).astype(np.int32)
    transformed = np.unique(transformed, axis=0)
    if transformed.shape[0] == 0:
        raise ValueError(f"变换后没有有效传感器点: {variant['name']}")
    return transformed


def apply_transform_sequence(c_seq, source_mask, wind_u, wind_v, variant):
    c_out = np.stack([apply_transform_2d(frame, variant, is_mask=False) for frame in c_seq], axis=0)
    source_out = apply_transform_2d(source_mask, variant, is_mask=True)

    u_out = wind_u.astype(np.float32).copy()
    v_out = wind_v.astype(np.float32).copy()
    if variant["kind"] == "mirror_x":
        u_out = -u_out
    elif variant["kind"] == "mirror_y":
        v_out = -v_out

    return c_out, source_out, u_out, v_out


def make_sparse_values(c_seq, coords, seed, noise_rel, noise_abs):
    xs = coords[:, 0]
    ys = coords[:, 1]
    values = c_seq[:, ys, xs].astype(np.float32)

    if noise_rel > 0.0 or noise_abs > 0.0:
        rng = np.random.default_rng(seed)
        noise_std = noise_rel * values + noise_abs
        values = values + rng.normal(0.0, noise_std, size=values.shape)

    values = np.clip(values, 0.0, 1.0).astype(np.float32)
    return values[..., None]


def copy_root_metadata(src, dst, input_h5, variants, coord_mode):
    for key, value in src.attrs.items():
        dst.attrs[key] = value

    dst.attrs["source_dataset"] = str(input_h5)
    dst.attrs["augmentation_type"] = "source_position_spatial_transform"
    dst.attrs["augmentation_variants"] = ",".join(v["name"] for v in variants)
    dst.attrs["coord_transform_mode"] = coord_mode

    for name, item in src.items():
        if not name.startswith("Sample_") and isinstance(item, h5py.Dataset):
            dst.create_dataset(name, data=item[:], compression="gzip")


def write_preview(output_h5, outdir, sample_index, time_index, max_variants):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir.mkdir(parents=True, exist_ok=True)
    with h5py.File(output_h5, "r") as f:
        keys = sorted(k for k in f.keys() if k.startswith("Sample_"))
        if not keys:
            raise RuntimeError(f"没有可预览的样本: {output_h5}")

        selected = keys[sample_index:sample_index + max_variants]
        frames = []
        titles = []
        vmax = 0.0
        for key in selected:
            g = f[key]
            frame = g["full_concentration"][time_index].astype(np.float32)
            frames.append(frame)
            titles.append(str(g.attrs.get("transform_name", key)))
            vmax = max(vmax, float(np.max(frame)))

    cols = min(4, len(frames))
    rows = math.ceil(len(frames) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.0 * rows), constrained_layout=True)
    axes = np.asarray(axes).reshape(rows, cols)

    last = None
    for ax, frame, title in zip(axes.ravel(), frames, titles):
        last = ax.imshow(frame, origin="lower", cmap="turbo", vmin=0.0, vmax=max(vmax, 1e-8))
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    for ax in axes.ravel()[len(frames):]:
        ax.axis("off")
    fig.colorbar(last, ax=axes.ravel().tolist(), shrink=0.82, label="Concentration")
    out = outdir / f"source_variant_preview_sample{sample_index:05d}_t{time_index}.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"[Saved preview] {out}")


def _groups_for_source_sample(h5_file, source_sample_index, max_variants):
    keys = sorted(k for k in h5_file.keys() if k.startswith("Sample_"))
    if not keys:
        raise RuntimeError(f"没有可视化样本: {h5_file.filename}")

    source_name = f"Sample_{source_sample_index:05d}"
    selected = [
        key for key in keys
        if str(h5_file[key].attrs.get("source_sample", "")) == source_name
    ]
    if not selected:
        variant_count = len(str(h5_file.attrs.get("augmentation_variants", "")).split(","))
        if variant_count <= 0:
            variant_count = max_variants
        start = source_sample_index * variant_count
        selected = keys[start:start + variant_count]
    return selected[:max_variants]


def _global_vmax_for_groups(h5_file, keys):
    vmax = 0.0
    for key in keys:
        c_seq = h5_file[key]["full_concentration"][:].astype(np.float32)
        vmax = max(vmax, float(np.max(c_seq)))
    return max(vmax, 1e-8)


def _reconstruct_full_variant_sequences(h5_file, max_variants, mask_id):
    variant_names = [
        name for name in str(h5_file.attrs.get("augmentation_variants", "")).split(",")
        if name
    ][:max_variants]
    if not variant_names:
        raise RuntimeError(f"H5 缺少 augmentation_variants 元信息: {h5_file.filename}")

    keys = sorted(k for k in h5_file.keys() if k.startswith("Sample_"))
    entries = []
    for variant_name in variant_names:
        matched = []
        for key in keys:
            group = h5_file[key]
            if str(group.attrs.get("transform_name", "")) != variant_name:
                continue
            if int(group.attrs.get("mask_id", -1)) != mask_id:
                continue
            if "frame_start" not in group.attrs:
                continue
            matched.append(group)

        if not matched:
            raise RuntimeError(
                f"找不到 transform={variant_name}, mask_id={mask_id} 的连续窗口。"
            )

        total_frames = max(
            int(group.attrs.get("frame_end", int(group.attrs["frame_start"]) + group["full_concentration"].shape[0] - 1))
            for group in matched
        ) + 1
        height, width = matched[0]["full_concentration"].shape[1:]
        c_sum = np.zeros((total_frames, height, width), dtype=np.float32)
        c_count = np.zeros((total_frames, 1, 1), dtype=np.float32)

        for group in matched:
            start = int(group.attrs["frame_start"])
            c_seq = group["full_concentration"][:].astype(np.float32)
            end = start + c_seq.shape[0]
            c_sum[start:end] += c_seq
            c_count[start:end] += 1.0

        if bool(np.any(c_count <= 0.0)):
            missing = np.flatnonzero(c_count[:, 0, 0] <= 0.0).tolist()
            raise RuntimeError(
                f"transform={variant_name} 的完整序列存在缺帧: {missing[:20]}"
            )
        entries.append((variant_name, c_sum / c_count, matched[0]))

    return entries


def _load_gif_entries(h5_file, sample_index, max_variants, full_sequence, mask_id):
    if full_sequence:
        return _reconstruct_full_variant_sequences(h5_file, max_variants, mask_id)

    keys = _groups_for_source_sample(h5_file, sample_index, max_variants)
    return [
        (
            str(h5_file[key].attrs.get("transform_name", key)),
            h5_file[key]["full_concentration"][:].astype(np.float32),
            h5_file[key],
        )
        for key in keys
    ]


def _global_vmax_for_entries(entries):
    vmax = 0.0
    for _, c_seq, _ in entries:
        vmax = max(vmax, float(np.max(c_seq)))
    return max(vmax, 1e-8)


def _draw_sensor_points(ax, group):
    coords = group["sparse_coords"][:]
    if coords.size == 0:
        return
    ax.scatter(
        coords[:, 0],
        coords[:, 1],
        s=2.0,
        c="white",
        alpha=0.35,
        linewidths=0,
    )


def write_variant_gifs(
    output_h5, outdir, sample_index, fps, max_variants, show_sensors,
    full_sequence, mask_id,
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import PillowWriter

    outdir.mkdir(parents=True, exist_ok=True)
    with h5py.File(output_h5, "r") as f:
        entries = _load_gif_entries(f, sample_index, max_variants, full_sequence, mask_id)
        if not entries:
            raise RuntimeError(f"找不到 source sample {sample_index}: {output_h5}")

        vmax = _global_vmax_for_entries(entries)
        saved = []
        for name, c_seq, group in entries:

            fig, ax = plt.subplots(figsize=(4.2, 4.0), constrained_layout=True)
            im = ax.imshow(c_seq[0], origin="lower", cmap="turbo", vmin=0.0, vmax=vmax)
            if show_sensors:
                _draw_sensor_points(ax, group)
            ax.set_title(f"{name} | t=0")
            ax.set_xticks([])
            ax.set_yticks([])
            fig.colorbar(im, ax=ax, shrink=0.82, label="Concentration")

            writer = PillowWriter(fps=fps)
            prefix = f"full_mask{mask_id}" if full_sequence else f"{sample_index:05d}"
            out = outdir / f"{prefix}_{name}.gif"
            with writer.saving(fig, out, dpi=120):
                for t in range(c_seq.shape[0]):
                    im.set_data(c_seq[t])
                    ax.set_title(f"{name} | t={t}")
                    writer.grab_frame()
            plt.close(fig)
            saved.append(out)
            print(f"[Saved gif] {out}")

        return saved


def write_variant_grid_gif(
    output_h5, outdir, sample_index, fps, max_variants, show_sensors,
    full_sequence, mask_id,
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import PillowWriter

    outdir.mkdir(parents=True, exist_ok=True)
    with h5py.File(output_h5, "r") as f:
        entries = _load_gif_entries(f, sample_index, max_variants, full_sequence, mask_id)
        if not entries:
            raise RuntimeError(f"找不到 source sample {sample_index}: {output_h5}")

        vmax = _global_vmax_for_entries(entries)
        names = [name for name, _, _ in entries]
        seqs = [seq for _, seq, _ in entries]
        groups = [group for _, _, group in entries]

        steps = min(seq.shape[0] for seq in seqs)
        cols = min(3, len(seqs))
        rows = math.ceil(len(seqs) / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.2 * rows), constrained_layout=True)
        axes = np.asarray(axes).reshape(rows, cols)

        ims = []
        for ax, seq, name, group in zip(axes.ravel(), seqs, names, groups):
            im = ax.imshow(seq[0], origin="lower", cmap="turbo", vmin=0.0, vmax=vmax)
            if show_sensors:
                _draw_sensor_points(ax, group)
            ax.set_title(name)
            ax.set_xticks([])
            ax.set_yticks([])
            ims.append(im)

        for ax in axes.ravel()[len(seqs):]:
            ax.axis("off")

        fig.colorbar(ims[0], ax=axes.ravel().tolist(), shrink=0.82, label="Concentration")
        prefix = f"full_mask{mask_id}" if full_sequence else f"{sample_index:05d}"
        out = outdir / f"{prefix}_all_variants_grid.gif"
        writer = PillowWriter(fps=fps)
        with writer.saving(fig, out, dpi=120):
            for t in range(steps):
                for im, seq in zip(ims, seqs):
                    im.set_data(seq[t])
                fig.suptitle(f"Source variants | t={t}", fontsize=12)
                writer.grab_frame()
        plt.close(fig)
        print(f"[Saved grid gif] {out}")
        return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-h5", type=Path, default=Path(DEFAULT_INPUT))
    parser.add_argument("--output-h5", type=Path, default=Path(DEFAULT_OUTPUT))
    parser.add_argument(
        "--variants",
        nargs="+",
        default=[
            "identity",
            "shift_16_0",
            "shift_-16_0",
            "shift_0_16",
            "shift_0_-16",
            "mirror_x",
            "mirror_y",
            "scale_0p9",
            "scale_1p1",
        ],
        help="支持 identity、mirror_x、mirror_y、shift_dx_dy、scale_0p9 等",
    )
    parser.add_argument("--noise-rel", type=float, default=0.02)
    parser.add_argument("--noise-abs", type=float, default=0.005)
    parser.add_argument(
        "--coord-mode",
        choices=["fixed", "transform"],
        default="fixed",
        help=(
            "fixed: 传感器坐标不变，只移动/镜像浓度场和源点，用于模拟同一传感器阵列下的变源位置；"
            "transform: 浓度场、源点和传感器坐标同步变换，用于空间一致性泛化实验。"
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preview-outdir", type=Path, default=None)
    parser.add_argument("--preview-sample-index", type=int, default=0)
    parser.add_argument("--preview-time-index", type=int, default=4)
    parser.add_argument("--preview-max-variants", type=int, default=9)
    parser.add_argument("--skip-build", action="store_true", help="跳过 H5 构造，只基于已有 output-h5 出预览或 GIF。")
    parser.add_argument("--gif-outdir", type=Path, default=None)
    parser.add_argument("--gif-sample-index", type=int, default=0)
    parser.add_argument("--gif-fps", type=int, default=3)
    parser.add_argument("--gif-max-variants", type=int, default=9)
    parser.add_argument("--gif-grid", action="store_true", help="额外输出所有变换场景的九宫格对比 GIF。")
    parser.add_argument("--gif-show-sensors", action="store_true", help="在 GIF 中叠加稀疏传感器位置。")
    parser.add_argument("--gif-full-sequence", action="store_true", help="按 frame_start/frame_end 拼接全部窗口，输出完整扩散过程。")
    parser.add_argument("--gif-mask-id", type=int, default=0, help="完整序列模式下使用哪个传感器布局。")
    args = parser.parse_args()

    variants = [parse_variant(text) for text in args.variants]
    args.output_h5.parent.mkdir(parents=True, exist_ok=True)

    if not args.skip_build:
        with h5py.File(args.input_h5, "r") as src, h5py.File(args.output_h5, "w") as dst:
            sample_keys = sorted(k for k in src.keys() if k.startswith("Sample_"))
            if not sample_keys:
                raise RuntimeError(f"输入 H5 里没有 Sample_XXXXX: {args.input_h5}")

            copy_root_metadata(src, dst, args.input_h5, variants, args.coord_mode)
            dst.attrs["total_samples"] = len(sample_keys) * len(variants)

            out_idx = 0
            for key in tqdm(sample_keys, desc="构造源位置变化数据集"):
                group = src[key]
                c_seq = group["full_concentration"][:].astype(np.float32)
                coords = group["sparse_coords"][:].astype(np.int32)
                wind_u = group["wind_u"][:].astype(np.float32)
                wind_v = group["wind_v"][:].astype(np.float32)
                source_mask = group["source_mask"][:].astype(np.float32)
                _, height, width = c_seq.shape

                for variant_id, variant in enumerate(variants):
                    c_out, source_out, u_out, v_out = apply_transform_sequence(
                        c_seq,
                        source_mask,
                        wind_u,
                        wind_v,
                        variant,
                    )
                    if args.coord_mode == "fixed":
                        out_coords = coords
                    else:
                        out_coords = transform_sparse_coords(coords, variant, height, width)

                    sparse_values = make_sparse_values(
                        c_out,
                        out_coords,
                        args.seed + out_idx * 17 + variant_id,
                        args.noise_rel,
                        args.noise_abs,
                    )

                    out_group = dst.create_group(f"Sample_{out_idx:05d}")
                    for attr_key, attr_value in group.attrs.items():
                        out_group.attrs[attr_key] = attr_value
                    out_group.attrs["source_sample"] = key
                    out_group.attrs["transform_name"] = variant["name"]
                    out_group.attrs["transform_kind"] = variant["kind"]
                    out_group.attrs["coord_transform_mode"] = args.coord_mode
                    out_group.attrs["num_sparse_sensors"] = int(out_coords.shape[0])

                    out_group.create_dataset("full_concentration", data=c_out, compression="gzip")
                    out_group.create_dataset("sparse_values", data=sparse_values, compression="gzip")
                    out_group.create_dataset("sparse_coords", data=out_coords, compression="gzip")
                    out_group.create_dataset("wind_u", data=u_out, compression="gzip")
                    out_group.create_dataset("wind_v", data=v_out, compression="gzip")
                    out_group.create_dataset("source_mask", data=source_out, compression="gzip")

                    out_idx += 1

        print(f"[Done] {args.output_h5}")
    else:
        print(f"[Skip build] use existing H5: {args.output_h5}")

    if args.preview_outdir is not None:
        write_preview(
            args.output_h5,
            args.preview_outdir,
            args.preview_sample_index,
            args.preview_time_index,
            args.preview_max_variants,
        )
    if args.gif_outdir is not None:
        write_variant_gifs(
            args.output_h5,
            args.gif_outdir,
            args.gif_sample_index,
            args.gif_fps,
            args.gif_max_variants,
            args.gif_show_sensors,
            args.gif_full_sequence,
            args.gif_mask_id,
        )
        if args.gif_grid:
            write_variant_grid_gif(
                args.output_h5,
                args.gif_outdir,
                args.gif_sample_index,
                args.gif_fps,
                args.gif_max_variants,
                args.gif_show_sensors,
                args.gif_full_sequence,
                args.gif_mask_id,
            )


if __name__ == "__main__":
    main()
