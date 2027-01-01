from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import PowerNorm

from train import activate_concentration, forward_model
from visualization.viz_mambano_avbp_paper import (
    C_ACTIVATION,
    ERR_GAMMA,
    EXTENT,
    GRID_SIZE,
    build_val_loader,
    get_display_limits,
    load_model,
    make_banded_cmap_norm,
)


OUTDIR = Path("viz_mambano_avbp/gif_compare")

# 生成几个验证样本的 GIF。
MAX_SAMPLES = 10

# GIF 播放速度。8 帧序列建议 2~4。
FPS = 2

# GIF 只看动态场，默认不画观测点，避免分散注意力。
SHOW_OBS_POINTS_IN_GIF = False
OBS_POINT_SIZE = 1.2
OBS_POINT_ALPHA = 0.20

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 10,
        "axes.linewidth": 0.7,
    }
)


def _prepare_display_arrays(pred, gt):
    err_raw = np.abs(pred - gt)
    conc_vmax, err_vmax = get_display_limits(gt, err_raw)
    conc_cmap, conc_norm, _ = make_banded_cmap_norm(conc_vmax)
    err_norm = PowerNorm(gamma=ERR_GAMMA, vmin=0.0, vmax=err_vmax)
    return gt, pred, err_raw, conc_cmap, conc_norm, err_norm, conc_vmax, err_vmax


def _obs_xy(obs_pos, obs_mask):
    valid = obs_mask[0].detach().cpu().numpy().astype(bool)
    obs = obs_pos[0].detach().cpu().numpy()[valid]
    obs_x = EXTENT[0] + obs[:, 0] / (GRID_SIZE - 1) * (EXTENT[1] - EXTENT[0])
    obs_y = EXTENT[2] + obs[:, 1] / (GRID_SIZE - 1) * (EXTENT[3] - EXTENT[2])
    return obs_x, obs_y


def save_gif(sample_idx, pred_c, gt, obs_pos, obs_mask):
    OUTDIR.mkdir(parents=True, exist_ok=True)

    pred = pred_c[0, :, 0].detach().cpu().numpy()
    gt_np = gt[0, :, 0].detach().cpu().numpy()

    (
        gt_show,
        pred_show,
        err_show,
        conc_cmap,
        conc_norm,
        err_norm,
        conc_vmax,
        err_vmax,
    ) = _prepare_display_arrays(pred, gt_np)

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.7), constrained_layout=True)
    titles = ["Ground Truth", "Ours Pred.", "Abs Error"]
    for ax, title in zip(axes, titles):
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlim(EXTENT[0], EXTENT[1])
        ax.set_ylim(EXTENT[2], EXTENT[3])
        ax.set_xticks([-20, 80, 180])
        ax.set_yticks([-100, 0, 100])
        ax.tick_params(length=2.0, width=0.6, labelsize=8, pad=1)

    im_gt = axes[0].imshow(
        gt_show[0],
        origin="lower",
        extent=EXTENT,
        cmap=conc_cmap,
        norm=conc_norm,
        interpolation="bicubic",
        aspect="equal",
    )
    im_pred = axes[1].imshow(
        pred_show[0],
        origin="lower",
        extent=EXTENT,
        cmap=conc_cmap,
        norm=conc_norm,
        interpolation="bicubic",
        aspect="equal",
    )
    im_err = axes[2].imshow(
        err_show[0],
        origin="lower",
        extent=EXTENT,
        cmap="inferno",
        norm=err_norm,
        interpolation="bilinear",
        aspect="equal",
    )

    if SHOW_OBS_POINTS_IN_GIF:
        obs_x, obs_y = _obs_xy(obs_pos, obs_mask)
        for ax in axes:
            ax.scatter(
                obs_x,
                obs_y,
                s=OBS_POINT_SIZE,
                c="white",
                alpha=OBS_POINT_ALPHA,
                linewidths=0,
                zorder=5,
            )

    cbar_conc = fig.colorbar(im_pred, ax=axes[:2], shrink=0.82, pad=0.02)
    cbar_conc.set_label("Concentration", fontsize=9)
    cbar_conc.ax.tick_params(labelsize=8)

    cbar_err = fig.colorbar(im_err, ax=axes[2], shrink=0.82, pad=0.02)
    cbar_err.set_label("Abs Error", fontsize=9)
    cbar_err.ax.tick_params(labelsize=8)

    frame_title = fig.suptitle("", fontsize=13, fontweight="bold")

    def update(frame_idx):
        im_gt.set_data(gt_show[frame_idx])
        im_pred.set_data(pred_show[frame_idx])
        im_err.set_data(err_show[frame_idx])
        frame_title.set_text(f"AVBP Reconstruction | sample {sample_idx} | t={frame_idx}")
        return im_gt, im_pred, im_err, frame_title

    anim = FuncAnimation(
        fig,
        update,
        frames=gt_show.shape[0],
        interval=1000 / FPS,
        blit=False,
        repeat=True,
    )

    out_path = OUTDIR / f"sample_{sample_idx:03d}_raw.gif"
    anim.save(out_path, writer=PillowWriter(fps=FPS))
    plt.close(fig)

    print(f"[Saved] {out_path}")
    print("[Display]", f"conc_vmax={conc_vmax:.6g}", f"err_vmax={err_vmax:.6g}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device)
    loader = build_val_loader()

    with torch.no_grad():
        for idx, batch in enumerate(loader):
            pred_c, _pred_src, _src_is_logit, y, meta, *_ = forward_model(
                model,
                batch,
                device,
                need_obs_dim=3,
            )

            pred_c = activate_concentration(pred_c, C_ACTIVATION)

            obs_pos, _val_seq, obs_mask = meta
            save_gif(idx, pred_c, y, obs_pos, obs_mask)

            if idx + 1 >= MAX_SAMPLES:
                break


if __name__ == "__main__":
    main()
