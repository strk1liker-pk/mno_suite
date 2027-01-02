from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from train import build_loaders, evaluation_concentration, forward_model
from visualization._inputs import check_outputs, frame_indices, input_file, model_for_plot


def lift_parser(output_name: str, *, still: bool = True) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", "--data-path", default="data/sample_1pct.h5")
    parser.add_argument("--checkpoint", "--ours-ckpt", required=True)
    parser.add_argument("--outdir", type=Path, default=Path("runs/visualization") / output_name)
    parser.add_argument("--grid-size", type=int, default=128)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--training-samples", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--sample-start", "--sample-index", type=int, default=0)
    parser.add_argument("--num-samples", type=int, default=1)
    if still:
        parser.add_argument("--time-indices", default="0,2,4,7")
    parser.add_argument("--embed-dim", type=int, default=32)
    parser.add_argument("--mambano-backbone", default="modified", choices=["stable", "modified"])
    parser.add_argument("--show-sensors", action="store_true")
    parser.add_argument("--c-activation", default="identity", choices=["identity", "sigmoid", "softplus"])
    return parser


def validation_samples(args):
    data = input_file(args.data_root)
    checkpoint = input_file(args.checkpoint)
    _, loader, _ = build_loaders(
        batch_size=1, training_samples=args.training_samples, grid_size=args.grid_size,
        data_root=str(data), num_workers=args.num_workers, stride=args.stride, seq_len=args.seq_len,
    )
    stop = args.sample_start + args.num_samples
    if args.sample_start < 0 or args.num_samples < 1 or stop > len(loader):
        raise ValueError(f"Requested validation range [{args.sample_start}, {stop}) exceeds {len(loader)} samples")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, obs_dim = model_for_plot(
        "mambano", checkpoint, args, loader.dataset, device,
        embed_dim=args.embed_dim, mambano_backbone=args.mambano_backbone,
    )
    for index in range(args.sample_start, stop):
        batch = loader.collate_fn([loader.dataset[index]])
        with torch.no_grad():
            raw, _, _, target, meta, *_ = forward_model(model, batch, device, need_obs_dim=obs_dim)
            pred = evaluation_concentration(raw, args.c_activation)
        pos, _, mask = meta
        # Convert normalized locations to image pixel centers exactly once.
        xy = pos[0].detach().cpu().numpy() * (args.grid_size - 1)
        yield (index, pred[0, :, 0].cpu().numpy(), target[0, :, 0].cpu().numpy(),
               xy, mask[0].cpu().numpy().astype(bool))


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
    show_sensors: bool,
) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    err = np.abs(pred - gt)

    conc_vmax = max(float(gt.max()), float(pred.max()), 1e-8)
    err_vmax = max(float(err.max()), 1e-8)
    valid = obs_mask.astype(bool)
    obs = obs_pos[valid]
    obs_x, obs_y = obs.T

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
            ("LIFT", pred[time_index], "turbo", conc_vmax),
            ("Abs Error", err[time_index], "inferno", err_vmax),
        ]
        for column, (title, value, cmap, vmax) in enumerate(panels):
            ax = axes[row, column]
            image = ax.imshow(
                value,
                origin="lower",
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

    fig.suptitle(f"LIFT reconstruction | validation sample {sample_idx}")
    if last_conc is not None:
        fig.colorbar(last_conc, ax=axes[:, :2], shrink=0.8, label="Concentration")
    if last_err is not None:
        fig.colorbar(last_err, ax=axes[:, 2], shrink=0.8, label="Abs Error")

    output_path = outdir / f"sample_{sample_idx:03d}.png"
    check_outputs(output_path, output_path.with_suffix(".pdf"))
    fig.savefig(output_path, dpi=220)
    fig.savefig(output_path.with_suffix(".pdf"))
    plt.close(fig)
    print(f"[Saved] {output_path}")


def main() -> None:
    args = lift_parser("reconstruction").parse_args()
    indices = frame_indices([int(x) for x in args.time_indices.split(",")], args.seq_len)
    for index, pred, gt, xy, mask in validation_samples(args):
        print(f"[Sample {index}] RMSE={rmse(pred, gt):.6g} | MAE={mae(pred, gt):.6g}")
        plot_one(index, pred, gt, xy, mask, indices, args.outdir, args.show_sensors)


if __name__ == "__main__":
    main()
