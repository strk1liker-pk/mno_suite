from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from train import build_loaders, evaluation_concentration, forward_model
from visualization._inputs import check_outputs, frame_indices, input_file, load_state, model_for_plot
from visualization.viz_comparison import make_zoom_slices, next_sample

__all__ = ["load_state", "main", "plot_panel"]


def active_rel_l1(pred: np.ndarray, gt: np.ndarray, threshold: float = 0.005) -> float:
    mask = gt > threshold
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.abs(pred[mask] - gt[mask])) / (np.mean(np.abs(gt[mask])) + 1e-8) * 100.0)


def rmse(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - gt) ** 2)))


def plot_panel(
    gt: np.ndarray,
    preds: dict[str, np.ndarray],
    time_indices: list[int],
    out_path: Path,
    title: str,
    zoom: tuple[slice, slice] | None = None,
) -> None:
    model_names = list(preds.keys())
    n_rows = len(time_indices)
    n_cols = 1 + len(model_names) * 2

    if zoom is not None:
        sy, sx = zoom
        gt_plot = gt[:, sy, sx]
        preds_plot = {name: value[:, sy, sx] for name, value in preds.items()}
    else:
        gt_plot = gt
        preds_plot = preds

    conc_values = [gt_plot[time_indices].reshape(-1)]
    for value in preds_plot.values():
        conc_values.append(value[time_indices].reshape(-1))
    conc_all = np.concatenate(conc_values)
    conc_vmax = max(float(np.percentile(conc_all, 99.5)), 1e-8)

    err_values = []
    for name in model_names:
        err_values.append(np.abs(preds_plot[name][time_indices] - gt_plot[time_indices]).reshape(-1))
    err_all = np.concatenate(err_values)
    err_vmax = max(float(np.percentile(err_all, 99.0)), 1e-8)

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(2.3 * n_cols, 2.1 * n_rows),
        squeeze=False,
        constrained_layout=True,
    )

    conc_im = None
    err_im = None
    for row, t_idx in enumerate(time_indices):
        ax = axes[row, 0]
        conc_im = ax.imshow(gt_plot[t_idx], origin="lower", cmap="turbo", vmin=0.0, vmax=conc_vmax, interpolation="nearest")
        ax.set_title("GT" if row == 0 else "")
        ax.set_ylabel(f"t={t_idx}")
        ax.set_xticks([])
        ax.set_yticks([])

        col = 1
        for name in model_names:
            pred = preds_plot[name][t_idx]
            err = np.abs(pred - gt_plot[t_idx])

            ax_pred = axes[row, col]
            conc_im = ax_pred.imshow(pred, origin="lower", cmap="turbo", vmin=0.0, vmax=conc_vmax, interpolation="nearest")
            if row == 0:
                ax_pred.set_title(f"{name} Pred")
            ax_pred.set_xticks([])
            ax_pred.set_yticks([])

            ax_err = axes[row, col + 1]
            err_im = ax_err.imshow(err, origin="lower", cmap="inferno", vmin=0.0, vmax=err_vmax, interpolation="nearest")
            if row == 0:
                ax_err.set_title(f"{name} Err")
            ax_err.set_xticks([])
            ax_err.set_yticks([])

            if row == n_rows - 1:
                ax_err.set_xlabel(
                    f"RMSE {rmse(pred, gt_plot[t_idx]):.4g}\n"
                    f"ActRel {active_rel_l1(pred, gt_plot[t_idx]):.1f}%"
                )
            col += 2

    fig.suptitle(title)
    if conc_im is not None:
        fig.colorbar(conc_im, ax=axes[:, [0, *range(1, n_cols, 2)]], shrink=0.8, label="Concentration")
    if err_im is not None:
        fig.colorbar(err_im, ax=axes[:, 2::2], shrink=0.8, label="Abs Error")

    check_outputs(out_path.with_suffix(".png"), out_path.with_suffix(".pdf"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".png"), dpi=220)
    fig.savefig(out_path.with_suffix(".pdf"), dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/sample_1pct.h5")
    parser.add_argument("--outdir", default="runs/visualization/baselines")
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--time-indices", default="0,2,4,7")
    parser.add_argument("--grid-size", type=int, default=128)
    parser.add_argument("--training-samples", type=int, default=0)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--c-activation", default="identity", choices=["identity", "sigmoid", "softplus"])
    methods = {"LMO": "lmo", "PINN": "pinn", "RecFNO": "recfno", "LSTM": "lstm"}
    for algo in methods.values():
        parser.add_argument(f"--{algo}-ckpt", type=Path)
    args = parser.parse_args()
    ckpts = {title: (algo, input_file(path)) for title, algo in methods.items()
             if (path := getattr(args, f"{algo}_ckpt")) is not None}
    if not ckpts:
        parser.error("Specify at least one baseline checkpoint, e.g. --lmo-ckpt FILE")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")

    _, val_loader, _ = build_loaders(
        batch_size=1,
        training_samples=args.training_samples,
        grid_size=args.grid_size,
        data_root=str(input_file(args.data_root)),
        num_workers=args.num_workers,
        stride=args.stride,
        seq_len=args.seq_len,
    )
    batch = next_sample(val_loader, args.sample_index)

    preds: dict[str, np.ndarray] = {}
    gt_np: np.ndarray | None = None

    with torch.no_grad():
        for name, (algo, ckpt_path) in ckpts.items():
            model, obs_dim = model_for_plot(algo, ckpt_path, args, val_loader.dataset, device)
            pred_c, _pred_src, _src_is_logit, y, *_ = forward_model(model, batch, device, need_obs_dim=obs_dim)
            pred_c = evaluation_concentration(pred_c, args.c_activation)
            preds[name] = pred_c.detach().cpu().numpy()[0, :, 0]
            if gt_np is None:
                gt_np = y.detach().cpu().numpy()[0, :, 0]
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    assert gt_np is not None
    time_indices = frame_indices([int(x) for x in args.time_indices.split(",")], gt_np.shape[0])
    outdir = Path(args.outdir)
    plot_panel(
        gt=gt_np,
        preds=preds,
        time_indices=time_indices,
        out_path=outdir / f"sample_{args.sample_index:03d}_full",
        title=f"Baseline comparison | sample {args.sample_index} | full field",
    )
    zoom = make_zoom_slices(gt_np, threshold=0.005, pad=10)
    plot_panel(
        gt=gt_np,
        preds=preds,
        time_indices=time_indices,
        out_path=outdir / f"sample_{args.sample_index:03d}_zoom",
        title=f"Baseline comparison | sample {args.sample_index} | plume zoom",
        zoom=zoom,
    )
    print(f"[Done] saved to {outdir.resolve()}")


if __name__ == "__main__":
    main()
