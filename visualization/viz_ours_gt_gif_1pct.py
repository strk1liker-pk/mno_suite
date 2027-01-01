from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation, PillowWriter

from train import activate_concentration, build_loaders, build_model, forward_model


DEFAULT_DATA_ROOT = (
    "data/avbp_structured_dataset_128_sparse_1pct.h5"
)
DEFAULT_OURS_CKPT = "runs/lift/1pct/checkpoints/best_mambano_smooth_modified_1pct.pth"
DEFAULT_OUTDIR = "viz_mambano_avbp/final_ours_gt_gif_1pct"
EXTENT = [-20.0, 180.0, -100.0, 100.0]


def load_ours_model(
    checkpoint_path: Path,
    device: torch.device,
    grid_size: int,
    embed_dim: int,
) -> torch.nn.Module:
    arch = {
        "embed_dim": embed_dim,
        "depth": 8,
        "conv_integration": "dw_sep",
        "lno_mode": "attn",
        "obs_val_in_dim": 3,
        "mambano_backbone": "modified",
    }
    model = build_model(
        algo="mambano",
        in_ch=4,
        out_ch=1,
        grid_size=grid_size,
        arch=arch,
        device=device,
    )

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint 不存在: {checkpoint_path}")
    blob = torch.load(str(checkpoint_path), map_location=device)
    state_dict = blob.get("state_dict", blob) if isinstance(blob, dict) else blob
    state_dict = {
        key.replace("module.", "", 1) if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }
    result = model.load_state_dict(state_dict, strict=False)
    missing = list(getattr(result, "missing_keys", []))
    unexpected = list(getattr(result, "unexpected_keys", []))
    if missing or unexpected:
        raise RuntimeError(
            f"Ours checkpoint 与当前 MambaNO 结构不一致: "
            f"missing={missing[:5]}, unexpected={unexpected[:5]}"
        )

    model.eval()
    print(f"[Load] {checkpoint_path} | missing=0 | unexpected=0")
    return model


def next_sample(loader, sample_index: int) -> tuple[torch.Tensor, ...]:
    for index, batch in enumerate(loader):
        if index == sample_index:
            return batch
    raise IndexError(f"sample-index={sample_index} 超出验证集长度。")


def concentration_vmax(gt: np.ndarray, pred: np.ndarray, percentile: float) -> float:
    # 色标固定在整段时间上，避免 GIF 播放时颜色忽明忽暗。
    values = np.concatenate([gt.reshape(-1), pred.reshape(-1)])
    positive = values[np.isfinite(values) & (values > 0)]
    if positive.size == 0:
        return 1e-8
    return max(float(np.percentile(positive, percentile)), 1e-8)


def save_gif(
    gt: np.ndarray,
    pred: np.ndarray,
    sample_index: int,
    outdir: Path,
    fps: int,
    dpi: int,
    vmax_percentile: float,
    interpolation: str,
) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)

    vmax = concentration_vmax(gt, pred, vmax_percentile)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 10,
            "axes.linewidth": 0.7,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.6), constrained_layout=True)
    for ax, title in zip(axes, ["Ground Truth", "Ours"]):
        ax.set_title(title, fontsize=12)
        ax.set_xlim(EXTENT[0], EXTENT[1])
        ax.set_ylim(EXTENT[2], EXTENT[3])
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.tick_params(length=2.0, width=0.6, labelsize=8, pad=1)

    gt_im = axes[0].imshow(
        gt[0],
        origin="lower",
        extent=EXTENT,
        cmap="turbo",
        vmin=0.0,
        vmax=vmax,
        interpolation=interpolation,
        aspect="equal",
    )
    pred_im = axes[1].imshow(
        pred[0],
        origin="lower",
        extent=EXTENT,
        cmap="turbo",
        vmin=0.0,
        vmax=vmax,
        interpolation=interpolation,
        aspect="equal",
    )
    cbar = fig.colorbar(pred_im, ax=axes, shrink=0.86, pad=0.02)
    cbar.set_label("Concentration", fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    title = fig.suptitle("", fontsize=13)

    def update(frame_idx: int):
        gt_im.set_data(gt[frame_idx])
        pred_im.set_data(pred[frame_idx])
        title.set_text(
            f"1% sparse reconstruction | sample {sample_index} | "
            f"frame={frame_idx}"
        )
        return gt_im, pred_im, title

    anim = FuncAnimation(
        fig,
        update,
        frames=gt.shape[0],
        interval=1000 / fps,
        blit=False,
        repeat=True,
    )

    out_path = outdir / f"sample_{sample_index:03d}_gt_ours.gif"
    anim.save(out_path, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    print(f"[Saved] {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    parser.add_argument("--ours-ckpt", default=DEFAULT_OURS_CKPT)
    parser.add_argument("--outdir", default=DEFAULT_OUTDIR)
    parser.add_argument("--sample-index", type=int, default=4)
    parser.add_argument("--grid-size", type=int, default=128)
    parser.add_argument("--training-samples", type=int, default=4048)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--embed-dim", type=int, default=32)
    parser.add_argument("--c-activation", default="identity", choices=["identity", "sigmoid", "softplus"])
    parser.add_argument("--vmax-percentile", type=float, default=99.5)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--interpolation", default="nearest", choices=["nearest", "bilinear"])
    args = parser.parse_args()

    data_root = Path(args.data_root)
    if not data_root.is_file():
        raise FileNotFoundError(f"数据文件不存在: {data_root}")
    if args.fps <= 0:
        raise ValueError("fps 必须大于 0。")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")
    print(f"[Data] {data_root}")

    _, val_loader, _ = build_loaders(
        batch_size=1,
        training_samples=args.training_samples,
        grid_size=args.grid_size,
        data_root=str(data_root),
        num_workers=args.num_workers,
        stride=args.stride,
        seq_len=args.seq_len,
    )
    batch = next_sample(val_loader, args.sample_index)
    model = load_ours_model(Path(args.ours_ckpt), device, args.grid_size, args.embed_dim)

    with torch.no_grad():
        pred_raw, _pred_src, _src_is_logit, target, *_ = forward_model(
            model,
            batch,
            device,
            need_obs_dim=3,
        )
        pred = activate_concentration(pred_raw, args.c_activation)

    pred_np = pred[0, :, 0].detach().cpu().numpy()
    gt_np = target[0, :, 0].detach().cpu().numpy()
    save_gif(
        gt=gt_np,
        pred=pred_np,
        sample_index=args.sample_index,
        outdir=Path(args.outdir),
        fps=args.fps,
        dpi=args.dpi,
        vmax_percentile=args.vmax_percentile,
        interpolation=args.interpolation,
    )


if __name__ == "__main__":
    main()
