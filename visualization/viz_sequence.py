import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import PowerNorm

from visualization._inputs import check_outputs
from visualization.viz_lift import lift_parser, validation_samples
from visualization.viz_reconstruction import ERR_GAMMA, get_display_limits, make_banded_cmap_norm


OBS_POINT_SIZE = 1.2
OBS_POINT_ALPHA = 0.20

def _prepare_display_arrays(pred, gt):
    err_raw = np.abs(pred - gt)
    conc_vmax, err_vmax = get_display_limits(gt, err_raw)
    conc_cmap, conc_norm, _ = make_banded_cmap_norm(conc_vmax)
    err_norm = PowerNorm(gamma=ERR_GAMMA, vmin=0.0, vmax=err_vmax)
    return gt, pred, err_raw, conc_cmap, conc_norm, err_norm, conc_vmax, err_vmax


@plt.rc_context({"font.family": "serif", "font.size": 10, "axes.linewidth": 0.7})
def save_gif(sample_idx, pred, gt_np, obs_pos, obs_mask, args):
    args.outdir.mkdir(parents=True, exist_ok=True)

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
    titles = ["Ground Truth", "LIFT", "Abs Error"]
    for ax, title in zip(axes, titles):
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.tick_params(length=2.0, width=0.6, labelsize=8, pad=1)

    im_gt = axes[0].imshow(
        gt_show[0],
        origin="lower",
        cmap=conc_cmap,
        norm=conc_norm,
        interpolation=args.interpolation,
        aspect="equal",
    )
    im_pred = axes[1].imshow(
        pred_show[0],
        origin="lower",
        cmap=conc_cmap,
        norm=conc_norm,
        interpolation=args.interpolation,
        aspect="equal",
    )
    im_err = axes[2].imshow(
        err_show[0],
        origin="lower",
        cmap="inferno",
        norm=err_norm,
        interpolation=args.interpolation,
        aspect="equal",
    )

    if args.show_sensors:
        obs_x, obs_y = obs_pos[obs_mask].T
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
        frame_title.set_text(f"LIFT reconstruction | sample {sample_idx} | t={frame_idx}")
        return im_gt, im_pred, im_err, frame_title

    anim = FuncAnimation(
        fig,
        update,
        frames=gt_show.shape[0],
        interval=1000 / args.fps,
        blit=False,
        repeat=True,
    )

    out_path = args.outdir / f"sample_{sample_idx:03d}_errors.gif"
    check_outputs(out_path)
    anim.save(out_path, writer=PillowWriter(fps=args.fps), dpi=args.dpi)
    plt.close(fig)

    print(f"[Saved] {out_path}")
    print("[Display]", f"conc_vmax={conc_vmax:.6g}", f"err_vmax={err_vmax:.6g}")


def main():
    parser = lift_parser("animation", still=False)
    parser.add_argument("--fps", type=int, default=2)
    parser.add_argument("--dpi", type=int, default=100)
    parser.add_argument("--interpolation", choices=["nearest", "bilinear", "bicubic"], default="nearest")
    args = parser.parse_args()
    if args.fps < 1 or args.dpi < 1:
        parser.error("--fps and --dpi must be positive")
    for index, pred, gt, xy, mask in validation_samples(args):
        save_gif(index, pred, gt, xy, mask, args)


if __name__ == "__main__":
    main()
