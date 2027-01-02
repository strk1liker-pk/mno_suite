import torch
import torch.nn as nn
import numpy as np

class GaussianFourierFeatureTransform(nn.Module):
    """
    Gaussian Fourier embedding of grid coordinates.
    """
    def __init__(self, mapping_size=256, scale=1.0):
        super().__init__()
        self._mapping_size = mapping_size
        self._scale = scale
        self.register_buffer("_B", torch.randn((2, mapping_size)) * scale)

    def forward(self, x):
        # x: [Batch, 2, H, W] -> [Batch, H, W, 2]
        x = x.permute(0, 2, 3, 1)
        # Projection: [Batch, H, W, mapping_size]
        x_proj = (2.0 * np.pi * x) @ self._B
        # [Batch, H, W, 2*mapping_size]
        out = torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)
        # Back to [Batch, 2*mapping_size, H, W]
        return out.permute(0, 3, 1, 2)

class SpatialResBlock(nn.Module):
    """
    Pre-activation block with group normalization and GELU.
    """
    def __init__(self, channels):
        super().__init__()
        self.norm1 = nn.GroupNorm(num_groups=8, num_channels=channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, padding_mode='reflect')
        self.act1 = nn.GELU()

        self.norm2 = nn.GroupNorm(num_groups=8, num_channels=channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, padding_mode='reflect')
        self.act2 = nn.GELU()

    def forward(self, x):
        res = x
        x = self.norm1(x)
        x = self.act1(x)
        x = self.conv1(x)

        x = self.norm2(x)
        x = self.act2(x)
        x = self.conv2(x)

        return x + res

class GasPINN(nn.Module):
    def __init__(self, in_ch, out_ch, grid_size, hidden_dim=128, depth=6, **kwargs):
        super(GasPINN, self).__init__()
        self.grid_size = grid_size

        self.fourier_dim = 64
        self.fourier_mapping = GaussianFourierFeatureTransform(mapping_size=self.fourier_dim // 2, scale=1.0)

        input_dim = in_ch + self.fourier_dim
        self.stem = nn.Sequential(
            nn.Conv2d(input_dim, hidden_dim, kernel_size=1),
            nn.GELU()
        )

        self.layers = nn.ModuleList([SpatialResBlock(hidden_dim) for _ in range(depth)])

        self.head_c = nn.Sequential(
            nn.GroupNorm(8, hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, out_ch, kernel_size=1)
        )

        self.head_src = nn.Sequential(
            nn.GroupNorm(8, hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, 1, kernel_size=1)
        )

    def forward(self, x, obs_pos=None, obs_val=None, obs_mask=None):
        is_5d = x.dim() == 5

        B = x.shape[0]
        H, W = x.shape[-2:]

        # All frames share the same spatial grid.
        if not hasattr(self, 'grid') or self.grid.shape[2:] != (H, W):
            y_coords = torch.linspace(-1, 1, H, device=x.device)
            x_coords = torch.linspace(-1, 1, W, device=x.device)
            grid_y, grid_x = torch.meshgrid(y_coords, x_coords, indexing='ij')
            current_grid = torch.stack((grid_x, grid_y), dim=0).unsqueeze(0)
            self.register_buffer('grid', current_grid, persistent=False)

        grid_batch = self.grid.expand(B, -1, -1, -1)
        coord_feat = self.fourier_mapping(grid_batch)

        if not is_5d:
            x_in = torch.cat([x, coord_feat], dim=1)
            h = self.stem(x_in)

            for layer in self.layers:
                h = layer(h)

            pred_c = self.head_c(h)
            pred_src = self.head_src(h)
            return {"pred_c": pred_c, "pred_src_logit": pred_src}

        T = x.shape[1]
        pred_c_list = []
        pred_src_list = []

        for t in range(T):
            x_t = x[:, t, ...]
            x_in = torch.cat([x_t, coord_feat], dim=1)

            h_t = self.stem(x_in)
            for layer in self.layers:
                h_t = layer(h_t)

            pred_c_list.append(self.head_c(h_t))
            pred_src_list.append(self.head_src(h_t))

        pred_c = torch.stack(pred_c_list, dim=1)
        pred_src = torch.stack(pred_src_list, dim=1)

        return {"pred_c": pred_c, "pred_src_logit": pred_src}
