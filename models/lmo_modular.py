import torch
import torch.nn as nn
from .lno_fusion import LNOFusion, _match_feat_dim

class ConvIntegrationBase(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

class DWSeparableConv(ConvIntegrationBase):
    def __init__(self, dim: int, kernel_size: int = 3, gn_groups: int = 8):
        super().__init__()
        pad = kernel_size // 2
        self.dw = nn.Conv2d(dim, dim, kernel_size, padding=pad, padding_mode='replicate', groups=dim, bias=False)
        self.pw = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.gn = nn.GroupNorm(num_groups=min(gn_groups, dim), num_channels=dim)
        self.act = nn.GELU()
    def forward(self, x):
        return self.act(self.gn(self.pw(self.dw(x))))

class Conv3x3GN(ConvIntegrationBase):
    def __init__(self, dim: int, kernel_size: int = 3, gn_groups: int = 8):
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Conv2d(dim, dim, kernel_size, padding=pad, padding_mode='replicate', bias=False)
        self.gn = nn.GroupNorm(num_groups=min(gn_groups, dim), num_channels=dim)
        self.act = nn.GELU()
    def forward(self, x):
        return self.act(self.gn(self.conv(x)))

def build_conv_integration(name: str, dim: int) -> ConvIntegrationBase:
    name = name.lower()
    if name in ("dw_sep", "dwseparable", "dwseparableconv"):
        return DWSeparableConv(dim)
    if name in ("conv3x3", "conv"):
        return Conv3x3GN(dim)
    raise ValueError(f"Unknown conv integration: {name}")

class DropPath(nn.Module):
    def __init__(self, drop_prob=0.):
        super().__init__()
        self.drop_prob = float(drop_prob)
    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x / keep * random_tensor

class LMOModuleBlock(nn.Module):
    def __init__(self, dim: int, conv_integration: ConvIntegrationBase, drop_path=0.0):
        super().__init__()
        self.conv_integration = conv_integration
        self.ffn = nn.Sequential(
            nn.Conv2d(dim, dim * 4, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(dim * 4, dim, kernel_size=1),
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x):
        y = self.conv_integration(x)
        x = x + self.drop_path(y)
        y = self.ffn(x)
        x = x + self.drop_path(y)
        return x

class LMO_Modular(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, grid_size: int, embed_dim: int = 64, depth: int = 8,
                 conv_integration_name: str = "dw_sep", use_lno: bool = False,
                 lno_mode: str = "attn", obs_val_in_dim: int = 3):
        super().__init__()
        self.use_lno = use_lno
        self.s = grid_size
        self.stem = nn.Conv2d(in_ch, embed_dim, kernel_size=1)
        blocks = []
        for _ in range(depth):
            blocks.append(
                LMOModuleBlock(
                    dim=embed_dim,
                    conv_integration=build_conv_integration(conv_integration_name, embed_dim),
                    drop_path=0.0
                )
            )
        self.blocks = nn.ModuleList(blocks)

        if use_lno:
            self.lno = LNOFusion(embed_dim=embed_dim, obs_val_in_dim=obs_val_in_dim,
                                 mode=lno_mode, grid_size=grid_size if lno_mode == "scatter" else None)
        else:
            self.lno = None

        heads = max(2, out_ch)
        self.head = nn.Conv2d(embed_dim, heads, kernel_size=1)

    def forward(self, x, obs_pos=None, obs_val=None, obs_mask=None):
        x = x.float()
        f = self.stem(x)
        for blk in self.blocks:
            f = blk(f)

        if self.lno is not None and obs_pos is not None and obs_val is not None and obs_mask is not None:
            obs_val = _match_feat_dim(obs_val, self.lno.obs_val_in_dim)
            f = self.lno(f, obs_pos, obs_val, obs_mask)

        y = self.head(f)
        return {"pred_c": y[:, :1], "pred_src": y[:, 1:2] if y.size(1) >= 2 else None}


class ConvGRUCell(nn.Module):
    """
    Recurrent bottleneck with spatially structured hidden states.
    """
    def __init__(self, input_dim: int, hidden_dim: int, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        self.conv_z = nn.Conv2d(input_dim + hidden_dim, hidden_dim, kernel_size, padding=padding, padding_mode='replicate')
        self.conv_r = nn.Conv2d(input_dim + hidden_dim, hidden_dim, kernel_size, padding=padding, padding_mode='replicate')
        self.conv_q = nn.Conv2d(input_dim + hidden_dim, hidden_dim, kernel_size, padding=padding, padding_mode='replicate')

    def forward(self, x: torch.Tensor, h: torch.Tensor | None):
        if h is None:
            h = torch.zeros(x.shape[0], self.conv_z.out_channels, x.shape[2], x.shape[3], device=x.device, dtype=x.dtype)

        cat_xh = torch.cat([x, h], dim=1)
        z = torch.sigmoid(self.conv_z(cat_xh))
        r = torch.sigmoid(self.conv_r(cat_xh))

        cat_xhr = torch.cat([x, r * h], dim=1)
        q = torch.tanh(self.conv_q(cat_xhr))

        h_next = (1 - z) * h + z * q
        return h_next


class Temporal_LMO_Modular(nn.Module):
    """
    Spatiotemporal architecture:
    (B, T, C, H, W) -> Spatial Encoder -> Temporal BKF -> ConvGRU -> Decoder -> (B, T, C, H, W)
    """
    def __init__(self, in_ch: int, out_ch: int, grid_size: int, embed_dim: int = 64, depth: int = 8,
                 conv_integration_name: str = "dw_sep", use_lno: bool = True,
                 lno_mode: str = "attn", obs_val_in_dim: int = 3):
        super().__init__()
        self.s = grid_size
        self.use_lno = use_lno

        self.stem = nn.Conv2d(in_ch, embed_dim, kernel_size=1)
        self.blocks = nn.ModuleList([
            LMOModuleBlock(dim=embed_dim, conv_integration=build_conv_integration(conv_integration_name, embed_dim))
            for _ in range(depth)
        ])

        if use_lno:
            self.lno = LNOFusion(embed_dim=embed_dim, obs_val_in_dim=obs_val_in_dim,
                                 mode=lno_mode, grid_size=grid_size if lno_mode == "scatter" else None)
        else:
            self.lno = None

        self.rnn = ConvGRUCell(input_dim=embed_dim, hidden_dim=embed_dim)

        heads = max(2, out_ch)
        self.head = nn.Conv2d(embed_dim, heads, kernel_size=1)

    def forward(self, x_seq, obs_pos, obs_val_seq, obs_mask):
        """
        x_seq: (batch, time, channels, H, W)
        obs_val_seq: (batch, time, sensors, features)
        obs_pos: (batch, sensors, 2), fixed across frames
        """
        B, T, C, H, W = x_seq.shape
        h = None

        out_c_list = []
        out_src_list = []

        for t in range(T):
            x_t = x_seq[:, t, ...]
            val_t = obs_val_seq[:, t, ...] if obs_val_seq is not None else None

            f = self.stem(x_t)
            for blk in self.blocks:
                f = blk(f)

            if self.lno is not None and obs_pos is not None and val_t is not None and obs_mask is not None:
                val_t_matched = _match_feat_dim(val_t, self.lno.obs_val_in_dim)
                f = self.lno(f, obs_pos, val_t_matched, obs_mask)

            h = self.rnn(f, h)

            y_t = self.head(h)
            pred_c_t = y_t[:, :1]
            pred_src_t = y_t[:, 1:2] if y_t.size(1) >= 2 else None

            out_c_list.append(pred_c_t)
            if pred_src_t is not None:
                out_src_list.append(pred_src_t)

        pred_c_seq = torch.stack(out_c_list, dim=1)
        pred_src_seq = torch.stack(out_src_list, dim=1) if out_src_list else None

        return {"pred_c": pred_c_seq, "pred_src_logit": pred_src_seq}
