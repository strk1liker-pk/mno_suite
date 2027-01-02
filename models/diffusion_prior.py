"""Shared denoiser architecture for pretraining and reconstruction."""
from pathlib import Path

import torch

from datasets.splits import check_partition


def build_diffusion_model(grid_size: int, seq_len: int, device: torch.device):
    from diffusers import UNet2DModel

    return UNet2DModel(
        sample_size=grid_size,
        in_channels=seq_len,
        out_channels=seq_len,
        layers_per_block=2,
        block_out_channels=(64, 128, 256, 512),
        down_block_types=("DownBlock2D", "DownBlock2D", "AttnDownBlock2D", "AttnDownBlock2D"),
        up_block_types=("AttnUpBlock2D", "AttnUpBlock2D", "UpBlock2D", "UpBlock2D"),
    ).to(device)


def load_prior(path, dataset, grid_size, seq_len, device):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Diffusion prior not found: {path}")
    blob = torch.load(path, map_location="cpu", weights_only=True)
    check_partition(blob, dataset.data_partition)
    if "state_dict" not in blob or "data_root" not in blob:
        raise ValueError("Expected a diffusion checkpoint with state_dict and data_root")
    if blob.get("seq_len", seq_len) != seq_len or blob.get("grid_size", grid_size) != grid_size:
        raise ValueError("Diffusion prior and reconstruction input dimensions differ")
    from diffusers import DDPMScheduler

    model = build_diffusion_model(grid_size, seq_len, device)
    model.load_state_dict(blob["state_dict"], strict=True)
    model.eval().requires_grad_(False)
    scheduler = DDPMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2")
    scheduler.alphas_cumprod = scheduler.alphas_cumprod.to(device)
    return model, scheduler
