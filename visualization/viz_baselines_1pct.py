from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from train import activate_concentration, build_loaders, build_model, forward_model


DEFAULT_DATA_ROOT = "data/avbp_structured_dataset_128_expanded.h5"
DEFAULT_LMO_CKPT = "checkpoints/best_lmo_1pct.pth"
DEFAULT_PINN_CKPT = "checkpoints/best_pinn_1pct.pth"
DEFAULT_RECFNO_CKPT = "checkpoints/best_recfno_1pct.pth"
DEFAULT_LSTM_CKPT = "checkpoints/best_lstm_1pct.pth"


def parse_time_indices(text: str) -> list[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def load_state(model: torch.nn.Module, ckpt_path: str, device: torch.device) -> None:
    blob = torch.load(ckpt_path, map_location=device)
    state_dict = blob.get("state_dict", blob) if isinstance(blob, dict) else blob
    cleaned = {
        key.replace("module.", "", 1) if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }
    model.load_state_dict(cleaned, strict=True)


def build_one_model(algo: str, device: torch.device, grid_size: int) -> torch.nn.Module:
    arch = {
        "embed_dim": 32,
        "depth": 8,
        "conv_integration": "dw_sep",
        "lno_mode": "attn",
        "obs_val_in_dim": 3,
    }
    model = build_model(algo, in_ch=4, out_ch=1, grid_size=grid_size, arch=arch, device=device)
    model.eval()
    return model


def next_sample(loader, sample_index: int) -> tuple[torch.Tensor, ...]:
    for idx, batch in enumerate(loader):
        if idx == sample_index:
            return batch
    raise IndexError(f"sample_index={sample_index} exceeds validation loader length")


def active_rel_l1(pred: np.ndarray, gt: np.ndarray, threshold: float = 0.005) -> float:
    mask = gt > threshold
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.abs(pred[mask] - gt[mask])) / (np.mean(np.abs(gt[mask])) + 1e-8) * 100.0)


def rmse(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - gt) ** 2)))


def mae(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - gt)))


def make_zoom_slices(gt: np.ndarray, threshold: float = 0.005, pad: int = 10) -> tuple[slice, slice]:
    active = np.any(gt > threshold, axis=0)
    ys, xs = np.where(active)
    if ys.size == 0:
        return slice(0, gt.shape[-2]), slice(0, gt.shape[-1])
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(gt.shape[-2], int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(gt.shape[-1], int(xs.max()) + pad + 1)
    return slice(y0, y1), slice(x0, x1)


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
        fig.colorbar(conc_im, ax=axes[:, 0::2], shrink=0.8, label="Concentration")
    if err_im is not None:
        fig.colorbar(err_im, ax=axes[:, 2::2], shrink=0.8, label="Abs Error")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".png"), dpi=220)
    fig.savefig(out_path.with_suffix(".pdf"), dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    parser.add_argument("--outdir", default="viz_baselines_1pct")
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--time-indices", default="0,2,4,7")
    parser.add_argument("--grid-size", type=int, default=128)
    parser.add_argument("--training-samples", type=int, default=4048)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--c-activation", default="identity", choices=["identity", "sigmoid", "softplus"])
    parser.add_argument("--lmo-ckpt", default=DEFAULT_LMO_CKPT)
    parser.add_argument("--pinn-ckpt", default=DEFAULT_PINN_CKPT)
    parser.add_argument("--recfno-ckpt", default=DEFAULT_RECFNO_CKPT)
    parser.add_argument("--lstm-ckpt", default=DEFAULT_LSTM_CKPT)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")

    _, val_loader, _ = build_loaders(
        batch_size=1,
        training_samples=args.training_samples,
        grid_size=args.grid_size,
        data_root=args.data_root,
        num_workers=args.num_workers,
        stride=args.stride,
        seq_len=args.seq_len,
    )
    batch = next_sample(val_loader, args.sample_index)

    ckpts = {
        "LMO": ("lmo", args.lmo_ckpt),
        "PINN": ("pinn", args.pinn_ckpt),
        "RecFNO": ("recfno", args.recfno_ckpt),
        "LSTM": ("lstm", args.lstm_ckpt),
    }

    preds: dict[str, np.ndarray] = {}
    gt_np: np.ndarray | None = None

    with torch.no_grad():
        for name, (algo, ckpt_path) in ckpts.items():
            model = build_one_model(algo, device=device, grid_size=args.grid_size)
            load_state(model, ckpt_path, device=device)
            pred_c, _pred_src, _src_is_logit, y, *_ = forward_model(model, batch, device, need_obs_dim=3)
            pred_c = activate_concentration(pred_c, args.c_activation)
            pred_c = torch.clamp(pred_c, 0.0, 1.0)
            preds[name] = pred_c.detach().cpu().numpy()[0, :, 0]
            if gt_np is None:
                gt_np = y.detach().cpu().numpy()[0, :, 0]
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    assert gt_np is not None
    time_indices = [idx for idx in parse_time_indices(args.time_indices) if idx < gt_np.shape[0]]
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
