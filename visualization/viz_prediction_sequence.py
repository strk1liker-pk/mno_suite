from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from visualization._inputs import check_outputs
from visualization.viz_lift import lift_parser, validation_samples


def concentration_vmax(gt: np.ndarray, pred: np.ndarray, percentile: float) -> float:
    # Fix the color scale across frames.
    values = np.concatenate([gt.reshape(-1), pred.reshape(-1)])
    positive = values[np.isfinite(values) & (values > 0)]
    if positive.size == 0:
        return 1e-8
    return max(float(np.percentile(positive, percentile)), 1e-8)


@plt.rc_context({"font.family": "serif", "font.size": 10, "axes.linewidth": 0.7})
def save_gif(
    gt: np.ndarray,
    pred: np.ndarray,
    sample_index: int,
    outdir: Path,
    fps: int,
    dpi: int,
    vmax_percentile: float,
    interpolation: str,
    xy: np.ndarray,
    show_sensors: bool,
) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)

    vmax = concentration_vmax(gt, pred, vmax_percentile)

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.6), constrained_layout=True)
    for ax, title in zip(axes, ["Ground Truth", "LIFT"]):
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.tick_params(length=2.0, width=0.6, labelsize=8, pad=1)

    gt_im = axes[0].imshow(
        gt[0],
        origin="lower",
        cmap="turbo",
        vmin=0.0,
        vmax=vmax,
        interpolation=interpolation,
        aspect="equal",
    )
    pred_im = axes[1].imshow(
        pred[0],
        origin="lower",
        cmap="turbo",
        vmin=0.0,
        vmax=vmax,
        interpolation=interpolation,
        aspect="equal",
    )
    if show_sensors:
        for ax in axes:
            ax.scatter(*xy.T, s=1.2, c="white", alpha=0.2, linewidths=0)
    cbar = fig.colorbar(pred_im, ax=axes, shrink=0.86, pad=0.02)
    cbar.set_label("Concentration", fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    title = fig.suptitle("", fontsize=13)

    def update(frame_idx: int):
        gt_im.set_data(gt[frame_idx])
        pred_im.set_data(pred[frame_idx])
        title.set_text(
            f"LIFT reconstruction | sample {sample_index} | "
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

    out_path = outdir / f"sample_{sample_index:03d}_comparison.gif"
    check_outputs(out_path)
    anim.save(out_path, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    print(f"[Saved] {out_path}")
    return out_path


def main() -> None:
    parser = lift_parser("animation", still=False)
    parser.add_argument("--vmax-percentile", type=float, default=99.5)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--interpolation", default="nearest", choices=["nearest", "bilinear"])
    args = parser.parse_args()

    if args.fps < 1 or args.dpi < 1 or not 0 < args.vmax_percentile <= 100:
        parser.error("Expected positive fps and dpi, and vmax-percentile in (0, 100]")
    for index, pred, gt, xy, mask in validation_samples(args):
        save_gif(gt, pred, index, args.outdir, args.fps, args.dpi, args.vmax_percentile,
                 args.interpolation, xy[mask], args.show_sensors)


if __name__ == "__main__":
    main()
