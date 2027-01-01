from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from datasets.splits import check_partition
from train import evaluation_concentration, build_loaders, build_model, forward_model


DEFAULT_DATA_PATH = "data/avbp_structured_dataset_128_sparse_1pct.h5"
DEFAULT_CKPT_PATH = "runs/lift/1pct/checkpoints/best_mambano_smooth_modified_1pct.pth"
DEFAULT_OUTDIR = "runs/figures/1pct"
EXTENT = [-20.0, 180.0, -100.0, 100.0]


def parse_time_indices(text: str) -> list[int]:
    return [int(value.strip()) for value in text.split(",") if value.strip()]


def load_model(
    checkpoint_path: Path,
    device: torch.device,
    grid_size: int,
    embed_dim: int,
    mambano_backbone: str,
    partition: dict,
    c_activation: str,
) -> torch.nn.Module:
    arch = {
        "embed_dim": embed_dim,
        "depth": 8,
        "conv_integration": "dw_sep",
        "lno_mode": "attn",
        "obs_val_in_dim": 3,
        "mambano_backbone": mambano_backbone,
    }
    blob = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
    check_partition(blob, partition)
    if blob.get("protocol", {}).get("c_activation", c_activation) != c_activation:
        raise ValueError("Plot activation differs from the checkpoint")
    arch.update(blob.get("arch", {}))
    model = build_model(
        algo="mambano",
        in_ch=4,
        out_ch=1,
        grid_size=grid_size,
        arch=arch,
        device=device,
    )

    state_dict = blob.get("state_dict", blob) if isinstance(blob, dict) else blob
    state_dict = {
        key.replace("module.", "", 1) if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }
    model.load_state_dict(state_dict, strict=True)

    epoch = blob.get("epoch", "unknown") if isinstance(blob, dict) else "unknown"
    print(f"[Load] checkpoint={checkpoint_path} | epoch={epoch} | missing=0 | unexpected=0")
    model.eval()
    return model


def rmse(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - gt) ** 2)))


def mae(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - gt)))


def plot_one(
    sample_idx: int,
    pred: np.ndarray,
    gt: np.ndarray,
    obs_pos: np.ndarray,
    obs_mask: np.ndarray,
    time_indices: list[int],
    outdir: Path,
    grid_size: int,
    show_sensors: bool,
) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    err = np.abs(pred - gt)

    conc_vmax = max(float(gt.max()), float(pred.max()), 1e-8)
    err_vmax = max(float(err.max()), 1e-8)
    valid = obs_mask.astype(bool)
    obs = obs_pos[valid]
    obs_x = EXTENT[0] + obs[:, 0] / (grid_size - 1) * (EXTENT[1] - EXTENT[0])
    obs_y = EXTENT[2] + obs[:, 1] / (grid_size - 1) * (EXTENT[3] - EXTENT[2])

    fig, axes = plt.subplots(
        len(time_indices),
        3,
        figsize=(9, 2.6 * len(time_indices)),
        constrained_layout=True,
        squeeze=False,
    )
    last_conc = None
    last_err = None
    for row, time_index in enumerate(time_indices):
        panels = [
            ("GT", gt[time_index], "turbo", conc_vmax),
            ("MambaNO Pred", pred[time_index], "turbo", conc_vmax),
            ("Abs Error", err[time_index], "inferno", err_vmax),
        ]
        for column, (title, value, cmap, vmax) in enumerate(panels):
            ax = axes[row, column]
            image = ax.imshow(
                value,
                origin="lower",
                extent=EXTENT,
                cmap=cmap,
                vmin=0.0,
                vmax=vmax,
                interpolation="nearest",
            )
            if column < 2:
                last_conc = image
                if show_sensors and column == 1:
                    ax.scatter(obs_x, obs_y, s=2, c="white", alpha=0.28, linewidths=0)
            else:
                last_err = image
                ax.text(
                    0.02,
                    0.96,
                    f"RMSE={rmse(pred[time_index], gt[time_index]):.4g}\n"
                    f"MAE={mae(pred[time_index], gt[time_index]):.4g}",
                    transform=ax.transAxes,
                    ha="left",
                    va="top",
                    fontsize=8,
                    color="white",
                    bbox={"facecolor": "black", "alpha": 0.45, "edgecolor": "none"},
                )
            if row == 0:
                ax.set_title(title)
            ax.set_ylabel(f"t={time_index}")
            ax.set_xlabel("x")

    fig.suptitle(f"MambaNO reconstruction | validation sample {sample_idx} | GT-scale display")
    if last_conc is not None:
        fig.colorbar(last_conc, ax=axes[:, :2], shrink=0.8, label="Concentration")
    if last_err is not None:
        fig.colorbar(last_err, ax=axes[:, 2], shrink=0.8, label="Abs Error")

    output_path = outdir / f"sample_{sample_idx:03d}.png"
    fig.savefig(output_path, dpi=220)
    fig.savefig(output_path.with_suffix(".pdf"))
    plt.close(fig)
    print(f"[Saved] {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", default=DEFAULT_DATA_PATH)
    parser.add_argument("--checkpoint", default=DEFAULT_CKPT_PATH)
    parser.add_argument("--outdir", default=DEFAULT_OUTDIR)
    parser.add_argument("--grid-size", type=int, default=128)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--training-samples", type=int, default=4048)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--sample-start", type=int, default=0)
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument("--time-indices", default="0,2,4,7")
    parser.add_argument("--embed-dim", type=int, default=32)
    parser.add_argument("--mambano-backbone", default="modified", choices=["stable", "modified"])
    parser.add_argument("--show-sensors", action="store_true")
    parser.add_argument("--c-activation", default="identity", choices=["identity", "sigmoid", "softplus"])
    args = parser.parse_args()

    data_path = Path(args.data_path)
    checkpoint_path = Path(args.checkpoint)
    if not data_path.is_file():
        raise FileNotFoundError(f"指定的数据文件不存在: {data_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"指定的 checkpoint 不存在: {checkpoint_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")
    print(f"[Data] {data_path}")
    print(f"[Output] {args.outdir}")
    _, val_loader, _ = build_loaders(
        batch_size=1,
        training_samples=args.training_samples,
        grid_size=args.grid_size,
        data_root=str(data_path),
        num_workers=args.num_workers,
        stride=1,
        seq_len=args.seq_len,
    )
    model = load_model(checkpoint_path, device, args.grid_size, args.embed_dim, args.mambano_backbone,
                       val_loader.dataset.data_partition, args.c_activation)

    time_indices = parse_time_indices(args.time_indices)
    drawn = 0
    with torch.no_grad():
        for sample_idx, batch in enumerate(val_loader):
            if sample_idx < args.sample_start:
                continue
            if drawn >= args.num_samples:
                break

            pred_raw, _pred_src, _src_is_logit, target, meta, *_ = forward_model(
                model, batch, device, need_obs_dim=3
            )
            pred = evaluation_concentration(pred_raw, args.c_activation)
            pred_np = pred[0, :, 0].detach().cpu().numpy()
            gt_np = target[0, :, 0].detach().cpu().numpy()
            obs_pos_norm, _obs_values, obs_mask = meta
            obs_pos = obs_pos_norm[0].detach().cpu().numpy() * (args.grid_size - 1)
            obs_mask_np = obs_mask[0].detach().cpu().numpy()

            valid_times = [time for time in time_indices if time < gt_np.shape[0]]
            if not valid_times:
                raise ValueError("指定的 time-indices 超出序列长度。")
            print(
                f"[Sample {sample_idx:03d}] "
                f"GT range=({gt_np.min():.6g}, {gt_np.max():.6g}) | "
                f"Pred raw range=({pred_raw.min().item():.6g}, {pred_raw.max().item():.6g}) | "
                f"Pred displayed range=({pred_np.min():.6g}, {pred_np.max():.6g}) | "
                f"RMSE={rmse(pred_np, gt_np):.6g} | MAE={mae(pred_np, gt_np):.6g}"
            )
            plot_one(
                sample_idx=sample_idx,
                pred=pred_np,
                gt=gt_np,
                obs_pos=obs_pos,
                obs_mask=obs_mask_np,
                time_indices=valid_times,
                outdir=Path(args.outdir),
                grid_size=args.grid_size,
                show_sensors=args.show_sensors,
            )
            drawn += 1

    if drawn == 0:
        raise RuntimeError("没有找到可绘制的验证样本。")


if __name__ == "__main__":
    main()
