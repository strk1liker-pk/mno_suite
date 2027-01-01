from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from train import activate_concentration, build_loaders, build_model, forward_model


# 数据路径必须与 checkpoint 的稀疏率一致，因此由运行命令显式指定。
DEFAULT_LMO_CKPT = "checkpoints/best_lmo_1pct.pth"
DEFAULT_PINN_CKPT = "checkpoints/best_pinn_1pct.pth"
DEFAULT_RECFNO_CKPT = "checkpoints/best_recfno_1pct.pth"
DEFAULT_LSTM_CKPT = "checkpoints/best_lstm_1pct.pth"


def parse_time_indices(text: str) -> list[int]:
    return [int(value.strip()) for value in text.split(",") if value.strip()]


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
    for index, batch in enumerate(loader):
        if index == sample_index:
            return batch
    raise IndexError(f"sample_index={sample_index} exceeds validation loader length")


def active_rel_l1(pred: np.ndarray, gt: np.ndarray, threshold: float = 0.005) -> float:
    mask = gt > threshold
    if not np.any(mask):
        return float("nan")
    numerator = np.mean(np.abs(pred[mask] - gt[mask]))
    denominator = np.mean(np.abs(gt[mask])) + 1e-8
    return float(numerator / denominator * 100.0)


def rmse(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - gt) ** 2)))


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

    if zoom is None:
        gt_plot = gt
        preds_plot = preds
    else:
        sy, sx = zoom
        gt_plot = gt[:, sy, sx]
        preds_plot = {name: value[:, sy, sx] for name, value in preds.items()}

    # 色标由目标场定义，避免某个模型的背景偏置拖坏全部子图的可读性。
    conc_vmax = max(float(np.percentile(gt_plot[time_indices], 99.5)), 1e-8)

    err_values = [
        np.abs(preds_plot[name][time_indices] - gt_plot[time_indices]).reshape(-1)
        for name in model_names
    ]
    err_vmax = max(float(np.percentile(np.concatenate(err_values), 99.0)), 1e-8)

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(2.3 * n_cols, 2.1 * n_rows),
        squeeze=False,
        constrained_layout=True,
    )
    conc_im = None
    err_im = None
    for row, time_index in enumerate(time_indices):
        gt_ax = axes[row, 0]
        conc_im = gt_ax.imshow(
            gt_plot[time_index], origin="lower", cmap="turbo",
            vmin=0.0, vmax=conc_vmax, interpolation="bilinear",
        )
        gt_ax.set_title("GT" if row == 0 else "")
        gt_ax.set_ylabel(f"t={time_index}")
        gt_ax.set_xticks([])
        gt_ax.set_yticks([])

        column = 1
        for name in model_names:
            pred_raw = preds_plot[name][time_index]
            err = np.abs(pred_raw - gt_plot[time_index])

            pred_ax = axes[row, column]
            conc_im = pred_ax.imshow(
                pred_raw, origin="lower", cmap="turbo",
                vmin=0.0, vmax=conc_vmax, interpolation="bilinear",
            )
            pred_ax.set_title(f"{name} Pred" if row == 0 else "")
            pred_ax.set_xticks([])
            pred_ax.set_yticks([])

            err_ax = axes[row, column + 1]
            err_im = err_ax.imshow(
                err, origin="lower", cmap="inferno",
                vmin=0.0, vmax=err_vmax, interpolation="bilinear",
            )
            err_ax.set_title(f"{name} Err" if row == 0 else "")
            err_ax.set_xticks([])
            err_ax.set_yticks([])
            column += 2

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
    parser.add_argument(
        "--data-root",
        required=True,
        help="必须填写与 checkpoint 训练稀疏率一致的 smooth sparse H5 文件。",
    )
    parser.add_argument("--outdir", default="viz_avbp_baselines_smooth")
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
    print(f"[Data] {args.data_root}")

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
            pred_c, _pred_src, _src_is_logit, target, *_ = forward_model(
                model, batch, device, need_obs_dim=3
            )
            pred_c = torch.clamp(activate_concentration(pred_c, args.c_activation), 0.0, 1.0)
            preds[name] = pred_c.detach().cpu().numpy()[0, :, 0]
            if gt_np is None:
                gt_np = target.detach().cpu().numpy()[0, :, 0]
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    assert gt_np is not None
    time_indices = [value for value in parse_time_indices(args.time_indices) if value < gt_np.shape[0]]
    if not time_indices:
        raise ValueError("time-indices 中没有可用的时间步。")

    outdir = Path(args.outdir)
    plot_panel(
        gt=gt_np,
        preds=preds,
        time_indices=time_indices,
        out_path=outdir / f"sample_{args.sample_index:03d}_full",
        title=f"Baseline comparison | sample {args.sample_index} | full field",
    )
    plot_panel(
        gt=gt_np,
        preds=preds,
        time_indices=time_indices,
        out_path=outdir / f"sample_{args.sample_index:03d}_zoom",
        title=f"Baseline comparison | sample {args.sample_index} | plume zoom",
        zoom=make_zoom_slices(gt_np, threshold=0.005, pad=10),
    )
    print(f"[Done] saved to {outdir.resolve()}")


if __name__ == "__main__":
    main()
