import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from diffusers import DDPMScheduler, UNet2DModel

from train import build_loaders, seed_all


def build_diffusion_model(grid_size: int, seq_len: int, device: torch.device) -> UNet2DModel:
    model = UNet2DModel(
        sample_size=grid_size,
        in_channels=seq_len,
        out_channels=seq_len,
        layers_per_block=2,
        block_out_channels=(64, 128, 256, 512),
        down_block_types=("DownBlock2D", "DownBlock2D", "AttnDownBlock2D", "AttnDownBlock2D"),
        up_block_types=("AttnUpBlock2D", "AttnUpBlock2D", "UpBlock2D", "UpBlock2D"),
    ).to(device)
    return model


def load_checkpoint(model: torch.nn.Module, ckpt_path: str, device: torch.device) -> None:
    ckpt_file = Path(ckpt_path)
    if not ckpt_file.exists():
        raise FileNotFoundError(f"找不到 diffusion checkpoint: {ckpt_file}")

    state = torch.load(str(ckpt_file), map_location=device)
    state_dict = state.get("state_dict", state) if isinstance(state, dict) else state
    model.load_state_dict(state_dict, strict=True)


def normalize_to_diffusion(clean: torch.Tensor) -> torch.Tensor:
    clean = torch.clamp(clean, 0.0, 1.0)
    return clean * 2.0 - 1.0


def denormalize_from_diffusion(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp((x + 1.0) / 2.0, 0.0, 1.0)


@torch.no_grad()
def predict_x0(
    model: UNet2DModel,
    scheduler: DDPMScheduler,
    clean_norm: torch.Tensor,
    timestep: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = clean_norm.device
    batch_size = clean_norm.shape[0]
    timesteps = torch.full((batch_size,), int(timestep), device=device, dtype=torch.long)
    noise = torch.randn(clean_norm.shape, generator=generator, device=device)
    noisy = scheduler.add_noise(clean_norm, noise, timesteps)

    noise_pred = model(noisy, timesteps, return_dict=False)[0]

    alpha_prod_t = scheduler.alphas_cumprod[timesteps].view(-1, 1, 1, 1)
    sqrt_alpha_bar = alpha_prod_t.sqrt()
    sqrt_one_minus = (1.0 - alpha_prod_t).sqrt()
    x0_pred = (noisy - sqrt_one_minus * noise_pred) / sqrt_alpha_bar

    return noisy, x0_pred, noise_pred


def make_dataloader(args):
    train_loader, val_loader, test_loader = build_loaders(
        batch_size=args.batch_size,
        training_samples=args.training_samples,
        grid_size=args.grid_size,
        data_root=args.data_root,
        num_workers=args.num_workers,
        stride=args.stride,
        seq_len=args.seq_len,
    )
    if args.split == "train":
        return train_loader
    if args.split == "test":
        return test_loader
    return val_loader


def take_batch(loader, batch_index: int):
    for idx, batch in enumerate(loader):
        if idx == batch_index:
            return batch
    raise RuntimeError(f"loader 里没有 batch_index={batch_index}")


def compute_metrics(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    err = pred - gt
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    return rmse, mae


def plot_denoise_grid(
    outdir: Path,
    sample_name: str,
    clean: np.ndarray,
    noisy_norm_by_t: dict[int, np.ndarray],
    denoised_by_t: dict[int, np.ndarray],
    frames: list[int],
    conc_vmax: float,
) -> None:
    outdir.mkdir(parents=True, exist_ok=True)

    n_rows = len(frames)
    n_t = len(denoised_by_t)
    n_cols = 1 + 3 * n_t
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(2.6 * n_cols, 2.5 * n_rows),
        constrained_layout=True,
    )
    if n_rows == 1:
        axes = axes[None, :]

    err_values = []
    for timestep, denoised in denoised_by_t.items():
        for frame_idx in frames:
            err_values.append(np.abs(denoised[frame_idx] - clean[frame_idx]).reshape(-1))
    err_vmax = max(float(np.percentile(np.concatenate(err_values), 99.0)), 1e-8)

    last_conc_im = None
    last_noisy_im = None
    last_err_im = None

    for row, frame_idx in enumerate(frames):
        col = 0
        ax = axes[row, col]
        last_conc_im = ax.imshow(
            clean[frame_idx],
            origin="lower",
            cmap="turbo",
            vmin=0.0,
            vmax=conc_vmax,
            interpolation="nearest",
        )
        if row == 0:
            ax.set_title("GT")
        ax.set_ylabel(f"t={frame_idx}")
        ax.set_xticks([])
        ax.set_yticks([])

        col += 1
        for timestep, denoised in denoised_by_t.items():
            noisy_norm = noisy_norm_by_t[timestep]
            ax = axes[row, col]
            last_noisy_im = ax.imshow(
                noisy_norm[frame_idx],
                origin="lower",
                cmap="coolwarm",
                vmin=-1.0,
                vmax=1.0,
                interpolation="nearest",
            )
            if row == 0:
                ax.set_title(f"Noisy t={timestep}")
            ax.set_xticks([])
            ax.set_yticks([])

            col += 1
            ax = axes[row, col]
            last_conc_im = ax.imshow(
                denoised[frame_idx],
                origin="lower",
                cmap="turbo",
                vmin=0.0,
                vmax=conc_vmax,
                interpolation="nearest",
            )
            if row == 0:
                ax.set_title(f"Pred x0 t={timestep}")
            ax.set_xticks([])
            ax.set_yticks([])

            col += 1
            err = np.abs(denoised[frame_idx] - clean[frame_idx])
            rmse, mae = compute_metrics(denoised[frame_idx], clean[frame_idx])

            ax = axes[row, col]
            last_err_im = ax.imshow(
                err,
                origin="lower",
                cmap="inferno",
                vmin=0.0,
                vmax=err_vmax,
                interpolation="nearest",
            )
            if row == 0:
                ax.set_title(f"Denoised Err t={timestep}")
            ax.text(
                0.02,
                0.98,
                f"RMSE={rmse:.4g}\nMAE={mae:.4g}",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=8,
                color="white",
                bbox=dict(facecolor="black", alpha=0.45, edgecolor="none"),
            )
            ax.set_xticks([])
            ax.set_yticks([])
            col += 1

    fig.colorbar(last_conc_im, ax=axes[:, 0], shrink=0.85, label="Concentration")
    fig.colorbar(last_noisy_im, ax=axes[:, 1::3], shrink=0.85, label="Noisy normalized")
    fig.colorbar(last_err_im, ax=axes[:, 3::3], shrink=0.85, label="Abs Error")
    fig.suptitle(sample_name)

    png = outdir / f"{sample_name}.png"
    pdf = outdir / f"{sample_name}.pdf"
    fig.savefig(png, dpi=220)
    fig.savefig(pdf)
    plt.close(fig)
    print(f"[Saved] {png}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="diffusion_checkpoints/best_diffusion_prior.pth")
    parser.add_argument(
        "--data-root",
        type=str,
        default="data/avbp_structured_dataset_128_expanded.h5",
    )
    parser.add_argument("--outdir", type=str, default="viz_diffusion_prior")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    parser.add_argument("--grid-size", type=int, default=128)
    parser.add_argument("--seq_len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--training-samples", type=int, default=4048)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--batch-index", type=int, default=0)
    parser.add_argument("--sample-count", type=int, default=2)
    parser.add_argument("--frames", type=int, nargs="+", default=[0, 2, 4, 7])
    parser.add_argument("--timesteps", type=int, nargs="+", default=[50, 200, 500, 900])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vmax-percentile", type=float, default=99.5)
    args = parser.parse_args()

    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")

    model = build_diffusion_model(args.grid_size, args.seq_len, device)
    load_checkpoint(model, args.ckpt, device)
    model.eval()

    scheduler = DDPMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2")
    scheduler.alphas_cumprod = scheduler.alphas_cumprod.to(device)

    loader = make_dataloader(args)
    batch = take_batch(loader, args.batch_index)
    conc_seq = batch[0].float().to(device)
    clean = conc_seq[:, :, 0, :, :]
    clean_norm = normalize_to_diffusion(clean)

    sample_count = min(args.sample_count, clean.shape[0])
    frames = [idx for idx in args.frames if 0 <= idx < args.seq_len]
    if not frames:
        raise ValueError("frames 为空，请指定 0 到 seq_len-1 之间的帧。")

    outdir = Path(args.outdir)
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed + args.batch_index)

    clean_np_all = clean.detach().cpu().numpy()
    conc_vmax = max(float(np.percentile(clean_np_all, args.vmax_percentile)), 1e-8)

    for sample_idx in range(sample_count):
        clean_one = clean_norm[sample_idx : sample_idx + 1]
        noisy_norm_by_t = {}
        denoised_by_t = {}

        for timestep in args.timesteps:
            noisy, x0_pred, _noise_pred = predict_x0(
                model=model,
                scheduler=scheduler,
                clean_norm=clean_one,
                timestep=timestep,
                generator=generator,
            )
            noisy_norm_by_t[int(timestep)] = noisy[0].detach().cpu().numpy()
            denoised_by_t[int(timestep)] = denormalize_from_diffusion(x0_pred)[0].detach().cpu().numpy()

        clean_np = denormalize_from_diffusion(clean_one)[0].detach().cpu().numpy()
        sample_name = f"{args.split}_batch{args.batch_index:03d}_sample{sample_idx:02d}"
        plot_denoise_grid(
            outdir=outdir,
            sample_name=sample_name,
            clean=clean_np,
            noisy_norm_by_t=noisy_norm_by_t,
            denoised_by_t=denoised_by_t,
            frames=frames,
            conc_vmax=conc_vmax,
        )

    print(f"[Done] 输出目录: {outdir.resolve()}")


if __name__ == "__main__":
    main()
