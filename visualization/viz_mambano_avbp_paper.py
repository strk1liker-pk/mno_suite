import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import BoundaryNorm, ListedColormap, PowerNorm
from torch.utils.data import DataLoader

from datasets.gas import GasDataset, collate_gas
from train import activate_concentration, build_model, forward_model


DATA_PATH = "data/avbp_structured_dataset_128_expanded.h5"
CKPT_PATH = "checkpoints/best_mambano_1pct.pth"

OUTDIR = Path("viz_mambano_avbp/paper_view_contour")
GRID_SIZE = 128
SEQ_LEN = 8
TRAINING_SAMPLES = 4048
BATCH_SIZE = 1
NUM_WORKERS = 0

C_ACTIVATION = "identity"
TIME_INDICES = [0, 2, 4, 7]
EXTENT = [-20.0, 180.0, -100.0, 100.0]

# =========================
# 显示参数：只影响画图，不改模型输出和指标
# =========================
# 浓度色标：只基于 GT 正值高分位数。
CONC_PERCENTILE_POSITIVE = 99.4
# 给色标上限留少量余量。太大就会让烟羽和背景混在一起。
CONC_VMAX_PAD = 1.05
# 如果你想固定全篇色标，可填数值，例如 0.03；None 表示自动。
MANUAL_CONC_VMAX = None


CONC_LEVEL_FRACTIONS = [0.0, 0.02, 0.045, 0.075, 0.115, 0.17, 0.24, 0.34, 0.48, 0.66, 0.84, 1.0]

ERR_PERCENTILE = 98.8
ERR_GAMMA = 0.70

# 误差图是否写 RMSE/MAE。论文图不需要就保持 False。
SHOW_ERROR_METRICS_TEXT = False

# 稀疏点不要抢画面。
SHOW_OBS_POINTS = True
OBS_POINT_SIZE = 1.4
OBS_POINT_ALPHA = 0.22

DPI = 300


plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.linewidth": 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def load_model(device):
    arch = dict(
        embed_dim=32,
        depth=8,
        conv_integration="dw_sep",
        lno_mode="attn",
        obs_val_in_dim=3,
    )

    model = build_model(
        algo="mambano",
        in_ch=4,
        out_ch=1,
        grid_size=GRID_SIZE,
        arch=arch,
        device=device,
    )

    ckpt = torch.load(CKPT_PATH, map_location=device)
    state_dict = ckpt.get("state_dict", ckpt)
    state_dict = {
        k.replace("module.", "", 1) if k.startswith("module.") else k: v
        for k, v in state_dict.items()
    }

    model.load_state_dict(state_dict, strict=True)

    model.eval()
    return model


def build_val_loader():
    data_file = Path(DATA_PATH)
    os.environ["DATA_ROOT"] = str(data_file.parent)
    os.environ["DATA_H5_HINT"] = str(data_file)

    ds = GasDataset(
        which="validation",
        nf=0,
        training_samples=TRAINING_SAMPLES,
        s=GRID_SIZE,
        in_dist=True,
        data_root=str(data_file.parent),
        return_sequence=True,
        seq_len=SEQ_LEN,
        window_stride=1,
    )

    return DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_gas,
    )


def positive_percentile(arr, percentile, fallback=1e-8):
    pos = arr[np.isfinite(arr) & (arr > 0)]
    if pos.size == 0:
        return fallback
    return max(float(np.percentile(pos, percentile)), fallback)


def make_banded_cmap_norm(vmax):
    """把连续浓度压成固定色阶：某个区间内颜色完全一致。"""
    fractions = np.asarray(CONC_LEVEL_FRACTIONS, dtype=np.float32)
    fractions = np.clip(fractions, 0.0, 1.0)
    fractions = np.unique(fractions)
    if fractions[0] > 0:
        fractions = np.insert(fractions, 0, 0.0)
    if fractions[-1] < 1:
        fractions = np.append(fractions, 1.0)

    boundaries = fractions * float(vmax)
    boundaries[0] = 0.0
    boundaries[-1] = float(vmax)

    base = plt.get_cmap("turbo")
    # 避免 turbo 最暗/最亮两端过硬，取中间颜色，更适合论文图。
    colors = base(np.linspace(0.00, 0.92, len(boundaries) - 1))
    cmap = ListedColormap(colors)
    cmap.set_under(colors[0])
    norm = BoundaryNorm(boundaries, cmap.N, clip=True)
    return cmap, norm, boundaries


def get_display_limits(gt, err):
    if MANUAL_CONC_VMAX is not None:
        conc_vmax = float(MANUAL_CONC_VMAX)
    else:
        gt_v = positive_percentile(gt, CONC_PERCENTILE_POSITIVE)
        conc_vmax = gt_v * CONC_VMAX_PAD

    err_vmax = max(float(np.percentile(err, ERR_PERCENTILE)), 1e-8)
    return conc_vmax, err_vmax


def add_obs_points(ax, obs_x, obs_y):
    if not SHOW_OBS_POINTS:
        return
    ax.scatter(
        obs_x,
        obs_y,
        s=OBS_POINT_SIZE,
        c="white",
        alpha=OBS_POINT_ALPHA,
        linewidths=0,
        zorder=5,
    )


def format_axis(ax, row, n_rows, col):
    ax.set_xlim(EXTENT[0], EXTENT[1])
    ax.set_ylim(EXTENT[2], EXTENT[3])
    ax.set_xticks([-20, 80, 180])
    ax.set_yticks([-100, 0, 100])
    ax.tick_params(length=2.0, width=0.6, labelsize=8, pad=1)
    if row != n_rows - 1:
        ax.set_xticklabels([])
    if col != 0:
        ax.set_yticklabels([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)


def plot_one(sample_idx, pred, gt, obs_pos, obs_mask):
    OUTDIR.mkdir(parents=True, exist_ok=True)

    pred = pred[0, :, 0].detach().cpu().numpy()
    gt = gt[0, :, 0].detach().cpu().numpy()
    err_raw = np.abs(pred - gt)

    conc_vmax, err_vmax = get_display_limits(gt, err_raw)

    n_rows = len(TIME_INDICES)
    fig = plt.figure(figsize=(8.2, 2.05 * n_rows))
    gs = fig.add_gridspec(
        n_rows,
        5,
        width_ratios=[1.0, 1.0, 1.0, 0.045, 0.045],
        wspace=0.08,
        hspace=0.10,
    )

    valid = obs_mask[0].detach().cpu().numpy().astype(bool)
    obs = obs_pos[0].detach().cpu().numpy()[valid]
    obs_x = EXTENT[0] + obs[:, 0] / (GRID_SIZE - 1) * (EXTENT[1] - EXTENT[0])
    obs_y = EXTENT[2] + obs[:, 1] / (GRID_SIZE - 1) * (EXTENT[3] - EXTENT[2])

    conc_cmap, conc_norm, _ = make_banded_cmap_norm(conc_vmax)
    err_norm = PowerNorm(gamma=ERR_GAMMA, vmin=0.0, vmax=err_vmax)

    last_im_conc = None
    last_im_err = None
    titles = ["Ground Truth", "Ours Pred.", "Abs Error"]

    for r, t in enumerate(TIME_INDICES):
        fields = [
            (gt[t], conc_cmap, conc_norm),
            (pred[t], conc_cmap, conc_norm),
            (err_raw[t], "inferno", err_norm),
        ]

        for c, (arr, cmap, norm) in enumerate(fields):
            ax = fig.add_subplot(gs[r, c])
            im = ax.imshow(
                arr, origin="lower", extent=EXTENT, cmap=cmap, norm=norm,
                interpolation="nearest", aspect="equal",
            )

            if c < 2:
                last_im_conc = im
            else:
                last_im_err = im

            add_obs_points(ax, obs_x, obs_y)

            if r == 0:
                ax.set_title(titles[c], fontsize=10, fontweight="bold", pad=4)
            if c == 0:
                ax.set_ylabel(f"t={t}", fontsize=9, fontweight="bold")
            format_axis(ax, r, n_rows, c)

        if SHOW_ERROR_METRICS_TEXT:
            rmse = np.sqrt(np.mean(err_raw[t] ** 2))
            mae = np.mean(err_raw[t])
            axes_err = fig.axes[-1]
            axes_err.text(
                0.02,
                0.96,
                f"RMSE={rmse:.4g}\nMAE={mae:.4g}",
                transform=axes_err.transAxes,
                ha="left",
                va="top",
                fontsize=7,
                color="white",
                bbox=dict(facecolor="black", alpha=0.38, edgecolor="none", pad=1.5),
            )

    cax_conc = fig.add_subplot(gs[:, 3])
    cbar_conc = fig.colorbar(last_im_conc, cax=cax_conc)
    cbar_conc.ax.set_title("Conc.", fontsize=8, pad=5)
    cbar_conc.ax.tick_params(labelsize=7, width=0.5, length=2)

    cax_err = fig.add_subplot(gs[:, 4])
    cbar_err = fig.colorbar(last_im_err, cax=cax_err)
    cbar_err.ax.set_title("Error", fontsize=8, pad=5)
    cbar_err.ax.tick_params(labelsize=7, width=0.5, length=2)

    fig.suptitle(
        f"AVBP Concentration Reconstruction | sample {sample_idx}",
        fontsize=11,
        fontweight="bold",
        y=0.995,
    )
    fig.subplots_adjust(left=0.055, right=0.965, top=0.925, bottom=0.055)

    png = OUTDIR / f"sample_{sample_idx:03d}_paper.png"
    pdf = OUTDIR / f"sample_{sample_idx:03d}_paper.pdf"
    fig.savefig(png, dpi=DPI, facecolor="white")
    fig.savefig(pdf, dpi=DPI, facecolor="white")
    plt.close(fig)

    print(f"[Saved] {png}")
    print(
        "[Display]",
        f"conc_vmax={conc_vmax:.6g}",
        f"err_vmax={err_vmax:.6g}",
    )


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

            gt = y
            obs_pos, _val_seq, obs_mask = meta

            plot_one(idx, pred_c, gt, obs_pos, obs_mask)

            if idx >= 9:
                break


if __name__ == "__main__":
    main()
