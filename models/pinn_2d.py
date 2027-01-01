import torch
import torch.nn as nn
import numpy as np

class GaussianFourierFeatureTransform(nn.Module):
    """
    高斯傅里叶特征映射。
    将默认scale从10降低到1.0，防止高频震荡导致训练不稳定。
    """
    def __init__(self, mapping_size=256, scale=1.0):
        super().__init__()
        self._mapping_size = mapping_size
        self._scale = scale
        # B 矩阵随机初始化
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
    加入 GroupNorm 和 GELU，提升训练稳定性。
    """
    def __init__(self, channels):
        super().__init__()
        # 1. GroupNorm: 不依赖 batch size，非常适合科学计算
        self.norm1 = nn.GroupNorm(num_groups=8, num_channels=channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, padding_mode='reflect')
        self.act1 = nn.GELU() # GELU 比 Tanh 更不容易梯度消失

        self.norm2 = nn.GroupNorm(num_groups=8, num_channels=channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, padding_mode='reflect')
        self.act2 = nn.GELU()

    def forward(self, x):
        res = x
        # Pre-activation ResNet 结构 (Norm -> Act -> Conv)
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

        # 1. 坐标编码 (输出 64 通道)
        self.fourier_dim = 64
        self.fourier_mapping = GaussianFourierFeatureTransform(mapping_size=self.fourier_dim // 2, scale=1.0)

        # 2. 输入投影
        input_dim = in_ch + self.fourier_dim
        self.stem = nn.Sequential(
            nn.Conv2d(input_dim, hidden_dim, kernel_size=1),
            nn.GELU()
        )

        # 3. 深层骨干 (改用带 Norm 的 Block)
        self.layers = nn.ModuleList([SpatialResBlock(hidden_dim) for _ in range(depth)])

        # 4. 双头输出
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

        # 提取 Batch 和宽高
        B = x.shape[0]
        H, W = x.shape[-2:]

        # 1. 动态生成静态坐标网格 (对所有时间帧通用)
        if not hasattr(self, 'grid') or self.grid.shape[2:] != (H, W):
            y_coords = torch.linspace(-1, 1, H, device=x.device)
            x_coords = torch.linspace(-1, 1, W, device=x.device)
            grid_y, grid_x = torch.meshgrid(y_coords, x_coords, indexing='ij')
            current_grid = torch.stack((grid_x, grid_y), dim=0).unsqueeze(0)
            # 使用 persistent=False 避免保存到 state_dict 中报错
            self.register_buffer('grid', current_grid, persistent=False)

        # 扩展 grid 到当前 Batch 大小，并生成高斯傅里叶特征
        grid_batch = self.grid.expand(B, -1, -1, -1)
        coord_feat = self.fourier_mapping(grid_batch)

        # ========================================================
        # 单帧输入 [B, C, H, W]
        # ========================================================
        if not is_5d:
            # 拼接输入特征与坐标特征
            x_in = torch.cat([x, coord_feat], dim=1)
            h = self.stem(x_in)

            for layer in self.layers:
                h = layer(h)

            pred_c = self.head_c(h)
            pred_src = self.head_src(h)
            return {"pred_c": pred_c, "pred_src_logit": pred_src}

        # ========================================================
        # 时变序列 [B, T, C, H, W]
        # ========================================================
        T = x.shape[1]
        pred_c_list = []
        pred_src_list = []

        # 按时间步逐帧推演，防止显存 OOM
        for t in range(T):
            x_t = x[:, t, ...]
            # 每一帧都拼接上静态的空间坐标特征
            x_in = torch.cat([x_t, coord_feat], dim=1)

            h_t = self.stem(x_in)
            for layer in self.layers:
                h_t = layer(h_t)

            pred_c_list.append(self.head_c(h_t))
            pred_src_list.append(self.head_src(h_t))

        # 重新沿着时间维度 T 进行拼接，还原回 5D 输出
        pred_c = torch.stack(pred_c_list, dim=1)
        pred_src = torch.stack(pred_src_list, dim=1)

        return {"pred_c": pred_c, "pred_src_logit": pred_src}
