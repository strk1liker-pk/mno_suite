import argparse
import math
from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm

from datasets.gas import validate_record
from datasets.preparation._fields import new_dataset, ordered_keys, source_link, sparse_values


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
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError(f"Invalid scale: {text}")
        return {"name": text, "kind": "scale", "scale": scale}
    raise ValueError(f"Unknown transform: {text}")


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
        raise ValueError(f"Unknown transform: {kind}")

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
        raise ValueError(f"Unknown transform: {kind}")

    x_round = np.rint(x_new).astype(np.int32)
    y_round = np.rint(y_new).astype(np.int32)
    valid = (x_round >= 0) & (x_round < width) & (y_round >= 0) & (y_round < height)
    transformed = np.column_stack([x_round[valid], y_round[valid]]).astype(np.int32)
    transformed = np.unique(transformed, axis=0)
    if transformed.shape[0] == 0:
        raise ValueError(f"No sensors remain after {variant['name']}")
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


def copy_root_metadata(src, dst, source, variants, coord_mode):
    for key, value in src.attrs.items():
        dst.attrs[key] = value

    dst.attrs["source_dataset"] = source
    dst.attrs["augmentation_type"] = "source_position_spatial_transform"
    dst.attrs["augmentation_variants"] = ",".join(v["name"] for v in variants)
    dst.attrs["coord_transform_mode"] = coord_mode


def write_preview(output_h5, outdir, sample_index, time_index, max_variants):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir.mkdir(parents=True, exist_ok=True)
    with h5py.File(output_h5, "r") as f:
        count = len(f.attrs["augmentation_variants"].split(","))
        start = sample_index * count
        selected = ordered_keys(f)[start:start + min(count, max_variants)]
        if sample_index < 0 or not selected:
            raise ValueError(f"Invalid preview sample index: {sample_index}")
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
    with out.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=220)
    plt.close(fig)
    print(f"[Saved preview] {out}")


def main():
    parser = argparse.ArgumentParser(description="Derive spatially transformed concentration windows.")
    parser.add_argument("--data-root", "--input-h5", dest="input_h5", type=Path, required=True)
    parser.add_argument("--output-h5", type=Path, required=True)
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
        help="identity, mirror_x, mirror_y, shift_dx_dy or scale_factor (e.g. scale_0p9)"
    )
    parser.add_argument("--noise-rel", type=float, default=0.02)
    parser.add_argument("--noise-abs", type=float, default=0.005)
    parser.add_argument(
        "--coord-mode",
        choices=["fixed", "transform"],
        default="fixed",
        help="Keep the sensors fixed or transform them together with the field.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preview-outdir", type=Path, default=None)
    parser.add_argument("--preview-sample-index", type=int, default=0)
    parser.add_argument("--preview-time-index", type=int, default=4)
    parser.add_argument("--preview-max-variants", type=int, default=9)
    args = parser.parse_args()

    variants = [parse_variant(text) for text in args.variants]
    if len(set(args.variants)) != len(args.variants):
        parser.error("Duplicate transforms")
    with h5py.File(args.input_h5, "r") as src, new_dataset(args.output_h5) as dst:
        sample_keys = ordered_keys(src)

        copy_root_metadata(src, dst, source_link(args.input_h5, args.output_h5), variants, args.coord_mode)
        dst.attrs["total_samples"] = len(sample_keys) * len(variants)
        dst.attrs["noise_rel"] = args.noise_rel
        dst.attrs["noise_abs"] = args.noise_abs
        dst.attrs["seed"] = args.seed
        if args.coord_mode == "transform":
            for key in ("num_sparse_sensors", "sparsity_ratio", "sparsity_ratio_percent"):
                if key in dst.attrs:
                    del dst.attrs[key]
            dst.attrs["layout_fixed_across_samples"] = False

        out_idx = 0
        for key in tqdm(sample_keys, desc="Transforming windows"):
            group = src[key]
            validate_record(group, None)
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

                values = sparse_values(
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
                out_group.create_dataset("sparse_values", data=values, compression="gzip")
                out_group.create_dataset("sparse_coords", data=out_coords, compression="gzip")
                out_group.create_dataset("wind_u", data=u_out, compression="gzip")
                out_group.create_dataset("wind_v", data=v_out, compression="gzip")
                out_group.create_dataset("source_mask", data=source_out, compression="gzip")

                out_idx += 1

    print(f"[Saved] {args.output_h5}")

    if args.preview_outdir is not None:
        write_preview(
            args.output_h5,
            args.preview_outdir,
            args.preview_sample_index,
            args.preview_time_index,
            args.preview_max_variants,
        )
if __name__ == "__main__":
    main()
