"""RecFNO adapter for gas concentration reconstruction."""
import sys
from pathlib import Path

import torch
import torch.nn as nn

_RECFNO_DIR = Path(__file__).resolve().parents[1] / "third_party" / "RecFNO"
if _RECFNO_DIR.is_dir() and str(_RECFNO_DIR) not in sys.path:
    sys.path.append(str(_RECFNO_DIR))

try:
    from model.fno import FNO2d as _FNO2d, SpectralConv2d
except ModuleNotFoundError as exc:
    if exc.name not in ("model", "model.fno"):
        raise
    try:
        from RecFNO.model.fno import FNO2d as _FNO2d, SpectralConv2d
    except ModuleNotFoundError as error:
        if error.name != "RecFNO":
            raise
        raise ImportError("Install RecFNO as described in README.md") from error


class _RecFNOHead(nn.Module):
    """
    Lightweight head to adapt FNO2d output to desired out_channels.
    RecFNO's FNO2d returns (B, H, W, 1) by default. This wraps/adjusts channels if needed.
    """
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        if out_ch == 1:
            self.proj = None
        else:
            self.proj = nn.Conv2d(1, out_ch, kernel_size=1)

    def forward(self, x):
        # x: (B, H, W, 1) from FNO2d
        if x.dim() == 4 and x.shape[-1] == 1:
            x = x.permute(0,3,1,2)  # (B,1,H,W)
        if self.proj is not None:
            x = self.proj(x)       # (B,out,H,W)
        return x

__all__ = ["RecFNOModel", "SpectralConv2d"]

class RecFNOModel(nn.Module):
    def __init__(self, in_channels: int, out_channels: int,
                 modes1: int = 16, modes2: int = 16, width: int = 64):
        super().__init__()
        # FNO2d 会在单通道观测特征上拼接两个坐标通道。
        self.lift = nn.Conv2d(in_channels, 1, kernel_size=1)  # (B,1,H,W)

        # RecFNO 主干
        self.backbone = _FNO2d(modes1=modes1, modes2=modes2, width=width)

        # 主输出头：把 (B,H,W,1) → (B,out,H,W)
        self.head = _RecFNOHead(in_ch=1, out_ch=out_channels)

        # 源热图分支：由 pred_c 生成 1 通道 logits，供 BCE-with-Logits
        self.src_head = nn.Conv2d(out_channels, 1, kernel_size=1)

        # 兼容占位
        self.register_buffer("beta_raw", torch.zeros(()))
        self.topk_alpha = 0.0
        self.topk_max   = 0

    def forward(self, x, *args, **kwargs):
        # x shape: [B, T, C, H, W]
        B, T, C, H, W = x.shape
        out_c, out_src = [], []

        # 逐帧调用二维算子，降低单次前向的峰值显存。
        for t in range(T):
            x_t = x[:, t, ...]
            # 适应 FNO 的输入格式 [B, H, W, 1]
            x_lifted = self.lift(x_t).permute(0, 2, 3, 1)

            with torch.amp.autocast('cuda', enabled=False):
                y_t = self.backbone(x_lifted.float())

            if y_t.dim() == 4 and y_t.shape[-1] == 1:
                y_t = y_t.permute(0, 3, 1, 2) # 回到 [B, 1, H, W]

            pred_c_t = self.head(y_t)
            pred_src_t = self.src_head(pred_c_t)

            out_c.append(pred_c_t)
            out_src.append(pred_src_t)

        # 拼装回 5D 时空张量 [B, T, C, H, W]
        pred_c = torch.stack(out_c, dim=1)
        pred_src_logit = torch.stack(out_src, dim=1)

        return {
            "pred_c": pred_c,
            "pred_src_logit": pred_src_logit
        }

    def print_size(self):
        n_params = sum(p.numel() for p in self.parameters())
        print(f"[RecFNO] Model params: {n_params/1e6:.3f} M")
        return n_params
