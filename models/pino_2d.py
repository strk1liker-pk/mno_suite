import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class SpectralConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, modes1, modes2):
        super(SpectralConv2d, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2

        self.scale = (1 / (in_channels * out_channels))
        self.weights1 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, dtype=torch.cfloat))

    def compl_mul2d(self, input, weights):
        return torch.einsum("bixy,ioxy->boxy", input, weights)

    def forward(self, x):
        batchsize = x.shape[0]
        # FFT 使用全精度计算。
        with torch.amp.autocast('cuda', enabled=False):
            x = x.float()
            x_ft = torch.fft.rfft2(x)

            out_ft = torch.zeros(batchsize, self.out_channels, x.size(-2), x.size(-1)//2 + 1, dtype=torch.cfloat, device=x.device)

            # 频域乘法
            out_ft[:, :, :self.modes1, :self.modes2] = \
                self.compl_mul2d(x_ft[:, :, :self.modes1, :self.modes2], self.weights1)
            out_ft[:, :, -self.modes1:, :self.modes2] = \
                self.compl_mul2d(x_ft[:, :, -self.modes1:, :self.modes2], self.weights2)

            x = torch.fft.irfft2(out_ft, s=(x.size(-2), x.size(-1)))
        return x

class GasPINO(nn.Module):
    def __init__(self, in_ch, out_ch, grid_size, width=32, modes=12, **kwargs):
        super(GasPINO, self).__init__()
        self.width = width
        # PINO 输入: 原始特征(in_ch) + grid(2) + sin(2) + cos(2) = in_ch + 6
        self.fc0 = nn.Linear(in_ch + 6, self.width)

        self.conv0 = SpectralConv2d(self.width, self.width, modes, modes)
        self.conv1 = SpectralConv2d(self.width, self.width, modes, modes)
        self.conv2 = SpectralConv2d(self.width, self.width, modes, modes)
        self.w0 = nn.Conv2d(self.width, self.width, 1)
        self.w1 = nn.Conv2d(self.width, self.width, 1)
        self.w2 = nn.Conv2d(self.width, self.width, 1)

        self.fc1 = nn.Linear(self.width, 128)

        # [修改 1] 主输出头 (浓度)
        self.fc2 = nn.Linear(128, out_ch)

        # [修改 2] 新增源头预测头 (Source Head)
        # 输入维度也是 128 (来自 fc1 的输出)
        self.fc_src = nn.Linear(128, 1)

    def forward(self, x, obs_pos=None, obs_val=None, obs_mask=None):
        B, C, H, W = x.shape

        # 1. 构造 Grid 特征
        if not hasattr(self, 'grid') or self.grid.shape[1:3] != (H, W):
            yx = torch.meshgrid(torch.linspace(0, 1, H, device=x.device), torch.linspace(0, 1, W, device=x.device), indexing='ij')
            self.grid = torch.stack(yx, dim=-1).unsqueeze(0) # [1, H, W, 2]

        grid = self.grid.expand(B, -1, -1, -1)
        grid_sin = torch.sin(2 * np.pi * grid)
        grid_cos = torch.cos(2 * np.pi * grid)

        # 转换维度以适应 Linear 层: [B, H, W, C]
        x_perm = x.permute(0, 2, 3, 1)
        x_in = torch.cat([x_perm, grid, grid_sin, grid_cos], dim=-1)

        x = self.fc0(x_in)
        x = x.permute(0, 3, 1, 2) # [B, width, H, W]

        # FNO Layers
        x1 = self.conv0(x)
        x2 = self.w0(x)
        x = F.gelu(x1 + x2)

        x1 = self.conv1(x)
        x2 = self.w1(x)
        x = F.gelu(x1 + x2)

        x1 = self.conv2(x)
        x2 = self.w2(x)
        x = x1 + x2

        # Output Layers
        # 此时 x shape: [B, width, H, W] -> permute -> [B, H, W, width]
        x = x.permute(0, 2, 3, 1)
        x = F.gelu(self.fc1(x))

        # [修改 3] 分别计算浓度和源头
        out_c = self.fc2(x)      # [B, H, W, out_ch]
        out_src = self.fc_src(x) # [B, H, W, 1]

        # 转换回 [B, C, H, W] 格式
        return {
            "pred_c": out_c.permute(0, 3, 1, 2),
            "pred_src_logit": out_src.permute(0, 3, 1, 2) # 现在有值了，不再是 None
        }
