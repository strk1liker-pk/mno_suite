import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap, PowerNorm
from visualization._inputs import check_outputs, frame_indices
from visualization.viz_lift import lift_parser, validation_samples


CONC_PERCENTILE_POSITIVE = 99.4
CONC_VMAX_PAD = 1.05
CONC_LEVEL_FRACTIONS = [0.0, 0.02, 0.045, 0.075, 0.115, 0.17, 0.24, 0.34, 0.48, 0.66, 0.84, 1.0]

ERR_PERCENTILE = 98.8
ERR_GAMMA = 0.70

OBS_POINT_SIZE = 1.4
OBS_POINT_ALPHA = 0.22

DPI = 300


def positive_percentile(arr, percentile, fallback=1e-8):
    pos = arr[np.isfinite(arr) & (arr > 0)]
    if pos.size == 0:
        return fallback
    return max(float(np.percentile(pos, percentile)), fallback)


def make_banded_cmap_norm(vmax):
    """Map the concentration range to a fixed set of color bands."""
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
    colors = base(np.linspace(0.00, 0.92, len(boundaries) - 1))
    cmap = ListedColormap(colors)
    cmap.set_under(colors[0])
    norm = BoundaryNorm(boundaries, cmap.N, clip=True)
    return cmap, norm, boundaries


def get_display_limits(gt, err):
    conc_vmax = positive_percentile(gt, CONC_PERCENTILE_POSITIVE) * CONC_VMAX_PAD

    err_vmax = max(float(np.percentile(err, ERR_PERCENTILE)), 1e-8)
    return conc_vmax, err_vmax


def add_obs_points(ax, obs_x, obs_y):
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
    ax.tick_params(length=2.0, width=0.6, labelsize=8, pad=1)
    if row != n_rows - 1:
        ax.set_xticklabels([])
    if col != 0:
        ax.set_yticklabels([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)


@plt.rc_context({"font.family": "serif", "font.size": 9, "axes.linewidth": 0.7, "pdf.fonttype": 42})
def plot_one(sample_idx, pred, gt, obs_pos, obs_mask, time_indices, outdir, show_sensors):
    outdir.mkdir(parents=True, exist_ok=True)
    err_raw = np.abs(pred - gt)

    conc_vmax, err_vmax = get_display_limits(gt, err_raw)

    n_rows = len(time_indices)
    fig = plt.figure(figsize=(8.2, 2.05 * n_rows))
    gs = fig.add_gridspec(
        n_rows,
        5,
        width_ratios=[1.0, 1.0, 1.0, 0.045, 0.045],
        wspace=0.08,
        hspace=0.10,
    )

    obs_x, obs_y = obs_pos[obs_mask].T

    conc_cmap, conc_norm, _ = make_banded_cmap_norm(conc_vmax)
    err_norm = PowerNorm(gamma=ERR_GAMMA, vmin=0.0, vmax=err_vmax)

    last_im_conc = None
    last_im_err = None
    titles = ["Ground Truth", "LIFT", "Abs Error"]

    for r, t in enumerate(time_indices):
        fields = [
            (gt[t], conc_cmap, conc_norm),
            (pred[t], conc_cmap, conc_norm),
            (err_raw[t], "inferno", err_norm),
        ]

        for c, (arr, cmap, norm) in enumerate(fields):
            ax = fig.add_subplot(gs[r, c])
            im = ax.imshow(
                arr, origin="lower", cmap=cmap, norm=norm,
                interpolation="nearest", aspect="equal",
            )

            if c < 2:
                last_im_conc = im
            else:
                last_im_err = im

            if show_sensors:
                add_obs_points(ax, obs_x, obs_y)

            if r == 0:
                ax.set_title(titles[c], fontsize=10, fontweight="bold", pad=4)
            if c == 0:
                ax.set_ylabel(f"t={t}", fontsize=9, fontweight="bold")
            format_axis(ax, r, n_rows, c)

    cax_conc = fig.add_subplot(gs[:, 3])
    cbar_conc = fig.colorbar(last_im_conc, cax=cax_conc)
    cbar_conc.ax.set_title("Conc.", fontsize=8, pad=5)
    cbar_conc.ax.tick_params(labelsize=7, width=0.5, length=2)

    cax_err = fig.add_subplot(gs[:, 4])
    cbar_err = fig.colorbar(last_im_err, cax=cax_err)
    cbar_err.ax.set_title("Error", fontsize=8, pad=5)
    cbar_err.ax.tick_params(labelsize=7, width=0.5, length=2)

    fig.suptitle(
        f"LIFT reconstruction | sample {sample_idx}",
        fontsize=11,
        fontweight="bold",
        y=0.995,
    )
    fig.subplots_adjust(left=0.055, right=0.965, top=0.925, bottom=0.055)

    png = outdir / f"sample_{sample_idx:03d}_contours.png"
    pdf = png.with_suffix(".pdf")
    check_outputs(png, pdf)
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
    args = lift_parser("contours").parse_args()
    indices = frame_indices([int(x) for x in args.time_indices.split(",")], args.seq_len)
    for index, pred, gt, xy, mask in validation_samples(args):
        plot_one(index, pred, gt, xy, mask, indices, args.outdir, args.show_sensors)


if __name__ == "__main__":
    main()
