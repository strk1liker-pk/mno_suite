from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _flatten_time(x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int] | None]:
    if x.dim() == 5:
        batch, steps, channels, height, width = x.shape
        return x.reshape(batch * steps, channels, height, width), (batch, steps)
    return x, None


def _append_coord_time_features(x: torch.Tensor) -> torch.Tensor:
    if x.dim() == 5:
        batch, steps, _channels, height, width = x.shape
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height, device=x.device, dtype=x.dtype),
            torch.linspace(-1.0, 1.0, width, device=x.device, dtype=x.dtype),
            indexing="ij",
        )
        xx = xx.view(1, 1, 1, height, width).expand(batch, steps, -1, -1, -1)
        yy = yy.view(1, 1, 1, height, width).expand(batch, steps, -1, -1, -1)
        tt = torch.linspace(-1.0, 1.0, steps, device=x.device, dtype=x.dtype)
        tt = tt.view(1, steps, 1, 1, 1).expand(batch, -1, 1, height, width)
        return torch.cat([x, xx, yy, tt], dim=2)

    if x.dim() == 4:
        batch, _channels, height, width = x.shape
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height, device=x.device, dtype=x.dtype),
            torch.linspace(-1.0, 1.0, width, device=x.device, dtype=x.dtype),
            indexing="ij",
        )
        xx = xx.view(1, 1, height, width).expand(batch, -1, -1, -1)
        yy = yy.view(1, 1, height, width).expand(batch, -1, -1, -1)
        tt = torch.zeros_like(xx)
        return torch.cat([x, xx, yy, tt], dim=1)

    raise ValueError(f"Expected 4D or 5D input, got {tuple(x.shape)}")


def _restore_time(y: torch.Tensor, shape: tuple[int, int] | None) -> torch.Tensor:
    if shape is None:
        return y
    batch, steps = shape
    return y.reshape(batch, steps, y.shape[1], y.shape[2], y.shape[3])


def _pack_output(pred_c: torch.Tensor, pred_src: torch.Tensor, shape: tuple[int, int] | None) -> dict[str, torch.Tensor]:
    return {
        "pred_c": _restore_time(pred_c, shape),
        "pred_src_logit": _restore_time(pred_src, shape),
    }


def _pack_concentration_only(pred_c: torch.Tensor, shape: tuple[int, int] | None) -> dict[str, torch.Tensor]:
    return {"pred_c": _restore_time(pred_c, shape)}


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.GroupNorm(num_groups=min(8, out_ch), num_channels=out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.GroupNorm(num_groups=min(8, out_ch), num_channels=out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNetBaseline(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, base_ch: int = 32):
        super().__init__()
        in_ch = in_ch + 3
        self.enc1 = ConvBlock(in_ch, base_ch)
        self.enc2 = ConvBlock(base_ch, base_ch * 2)
        self.enc3 = ConvBlock(base_ch * 2, base_ch * 4)
        self.pool = nn.AvgPool2d(2)
        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, 2, stride=2)
        self.dec2 = ConvBlock(base_ch * 4, base_ch * 2)
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, 2, stride=2)
        self.dec1 = ConvBlock(base_ch * 2, base_ch)
        self.head_c = nn.Conv2d(base_ch, out_ch, 1)
        self.head_src = nn.Conv2d(base_ch, 1, 1)

    def forward(self, x: torch.Tensor, *args, **kwargs) -> dict[str, torch.Tensor]:
        x = _append_coord_time_features(x)
        x, time_shape = _flatten_time(x)
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        y = self.up2(e3)
        y = self.dec2(torch.cat([y, e2], dim=1))
        y = self.up1(y)
        y = self.dec1(torch.cat([y, e1], dim=1))
        return _pack_output(self.head_c(y), self.head_src(y), time_shape)


class ResidualConvBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(num_groups=min(8, channels), num_channels=channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(num_groups=min(8, channels), num_channels=channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class ResNetBaseline(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, hidden_dim: int = 64, depth: int = 8):
        super().__init__()
        in_ch = in_ch + 3
        self.stem = nn.Conv2d(in_ch, hidden_dim, 3, padding=1)
        self.blocks = nn.Sequential(*[ResidualConvBlock(hidden_dim) for _ in range(depth)])
        self.head_c = nn.Conv2d(hidden_dim, out_ch, 1)
        self.head_src = nn.Conv2d(hidden_dim, 1, 1)

    def forward(self, x: torch.Tensor, *args, **kwargs) -> dict[str, torch.Tensor]:
        x = _append_coord_time_features(x)
        x, time_shape = _flatten_time(x)
        h = self.blocks(self.stem(x))
        return _pack_output(self.head_c(h), self.head_src(h), time_shape)


class ShallowCNNBaseline(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, hidden_dim: int = 32):
        super().__init__()
        in_ch = in_ch + 3
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hidden_dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.GELU(),
        )
        self.head_c = nn.Conv2d(hidden_dim, out_ch, 3, padding=1)
        self.head_src = nn.Conv2d(hidden_dim, 1, 3, padding=1)

    def forward(self, x: torch.Tensor, *args, **kwargs) -> dict[str, torch.Tensor]:
        x = _append_coord_time_features(x)
        x, time_shape = _flatten_time(x)
        h = self.net(x)
        return _pack_output(self.head_c(h), self.head_src(h), time_shape)


class LegacyPFSBaseline(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, hidden_dim: int = 32):
        super().__init__()
        in_ch = in_ch + 3
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hidden_dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, out_ch, 3, padding=1),
        )

    def forward(self, x: torch.Tensor, *args, **kwargs) -> dict[str, torch.Tensor]:
        x = _append_coord_time_features(x)
        x, time_shape = _flatten_time(x)
        return _pack_concentration_only(self.net(x), time_shape)


class SpectralConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        scale = 1.0 / (in_channels * out_channels)
        self.weights1 = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat))

    @staticmethod
    def compl_mul2d(input_fft: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bixy,ioxy->boxy", input_fft, weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _channels, height, width = x.shape
        x_ft = torch.fft.rfft2(x)
        out_ft = torch.zeros(
            batch,
            self.out_channels,
            height,
            width // 2 + 1,
            dtype=torch.cfloat,
            device=x.device,
        )
        m1 = min(self.modes1, height)
        m2 = min(self.modes2, width // 2 + 1)
        out_ft[:, :, :m1, :m2] = self.compl_mul2d(x_ft[:, :, :m1, :m2], self.weights1[:, :, :m1, :m2])
        out_ft[:, :, -m1:, :m2] = self.compl_mul2d(x_ft[:, :, -m1:, :m2], self.weights2[:, :, :m1, :m2])
        return torch.fft.irfft2(out_ft, s=(height, width))


class FNOBlock(nn.Module):
    def __init__(self, width: int, modes1: int, modes2: int):
        super().__init__()
        self.spectral = SpectralConv2d(width, width, modes1, modes2)
        self.pointwise = nn.Conv2d(width, width, 1)
        self.norm = nn.GroupNorm(num_groups=min(8, width), num_channels=width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.norm(self.spectral(x) + self.pointwise(x)))


class FNOBaseline(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, width: int = 64, depth: int = 4, modes1: int = 16, modes2: int = 16):
        super().__init__()
        in_ch = in_ch + 3
        self.lift = nn.Conv2d(in_ch, width, 1)
        self.blocks = nn.Sequential(*[FNOBlock(width, modes1, modes2) for _ in range(depth)])
        self.head_c = nn.Sequential(nn.Conv2d(width, width, 1), nn.GELU(), nn.Conv2d(width, out_ch, 1))
        self.head_src = nn.Conv2d(width, 1, 1)

    def forward(self, x: torch.Tensor, *args, **kwargs) -> dict[str, torch.Tensor]:
        x = _append_coord_time_features(x)
        x, time_shape = _flatten_time(x)
        h = self.blocks(self.lift(x.float()))
        return _pack_output(self.head_c(h), self.head_src(h), time_shape)


class DeepONetBaseline(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, grid_size: int, latent_dim: int = 128, sensor_count: int | None = None):
        super().__init__()
        if sensor_count is None or sensor_count <= 0:
            raise ValueError("DeepONetBaseline requires a positive sensor_count.")
        self.grid_size = grid_size
        self.latent_dim = latent_dim
        self.sensor_count = sensor_count
        self.branch = nn.Sequential(
            nn.Linear(sensor_count, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.trunk = nn.Sequential(
            nn.Linear(3, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.bias_c = nn.Parameter(torch.zeros(1))
        coords = torch.linspace(-1.0, 1.0, grid_size)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("coords", torch.stack([xx, yy], dim=-1).reshape(-1, 2), persistent=False)

    def forward(self, x: torch.Tensor, obs_pos=None, obs_val=None, obs_mask=None) -> dict[str, torch.Tensor]:
        if x.dim() != 5:
            raise ValueError("DeepONetBaseline expects temporal input shaped (B,T,C,H,W).")
        if obs_val is None or obs_mask is None:
            raise ValueError("DeepONetBaseline requires sparse sensor values from forward_model.")

        batch, steps, _channels, height, width = x.shape
        if height != self.grid_size or width != self.grid_size:
            raise ValueError(f"DeepONetBaseline expects {self.grid_size}x{self.grid_size}, got {height}x{width}")

        sensor_values = obs_val[..., 0].float() * obs_mask[:, None, :].to(dtype=x.dtype)
        if sensor_values.shape[-1] != self.sensor_count:
            raise ValueError(
                f"DeepONetBaseline expected {self.sensor_count} sensors, got {sensor_values.shape[-1]}"
            )
        branch_input = sensor_values.reshape(batch * steps, sensor_values.shape[-1])
        branch = self.branch(branch_input)

        coords = self.coords.to(device=x.device, dtype=branch.dtype)
        times = torch.linspace(-1.0, 1.0, steps, device=x.device, dtype=branch.dtype)
        times = times.view(1, steps, 1, 1).expand(batch, -1, coords.shape[0], -1)
        coords_bt = coords.view(1, 1, coords.shape[0], 2).expand(batch, steps, -1, -1)
        trunk_input = torch.cat([coords_bt, times], dim=-1).reshape(batch * steps * coords.shape[0], 3)
        trunk = self.trunk(trunk_input).reshape(batch * steps, coords.shape[0], self.latent_dim)

        pred = torch.einsum("bl,bnl->bn", branch, trunk) / math.sqrt(self.latent_dim)
        pred = pred.reshape(batch, steps, 1, height, width) + self.bias_c
        return {"pred_c": pred}


class CNOBaseline(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, grid_size: int, hidden_dim: int = 32, depth: int = 2):
        super().__init__()
        in_ch = in_ch + 3
        try:
            from CNOModule import CNO
        except Exception as exc:
            raise ImportError("The CNO baseline requires CNOModule.CNO and its filtered activations.") from exc

        self.cno = CNO(
            in_dim=in_ch,
            out_dim=max(2, out_ch),
            in_size=grid_size,
            N_layers=depth,
            N_res=2,
            N_res_neck=4,
            channel_multiplier=hidden_dim,
        )

    def forward(self, x: torch.Tensor, *args, **kwargs) -> dict[str, torch.Tensor]:
        x = _append_coord_time_features(x)
        x, time_shape = _flatten_time(x)
        y = self.cno(x.float())
        return _pack_output(y[:, :1], y[:, 1:2], time_shape)
