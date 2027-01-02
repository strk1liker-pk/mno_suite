"""Adapt LMO's convolution and scan blocks to gas concentration fields."""

from __future__ import annotations
import sys
from pathlib import Path
import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_LMO_MODELS_DIR = _REPO_ROOT / "third_party" / "LMO_v2" / "models"
if not _LMO_MODELS_DIR.exists():
    raise ImportError(f"Expected the LMO implementation in {_LMO_MODELS_DIR}")
if str(_LMO_MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(_LMO_MODELS_DIR))

try:
    from lmo import Convolution as _Convolution, Scanning as _Scanning
except Exception as e:
    raise ImportError(
        "Cannot import Convolution and Scanning from third_party/LMO_v2/models/lmo.py: "
        f"{e!r}"
    )

class _LMOBlock_NoDC(nn.Module):
    """
    Apply convolution and scanning in a residual block. The gas adapter omits the MRI data-consistency step.
    """
    def __init__(self, num_channels: int, conv_size: int, conv_mode: str = "orignal_dinner"):
        super().__init__()
        conv = None
        try:
            conv = _Convolution(channels=num_channels, size=conv_size, activation="cno_lrelu")
        except TypeError:
            conv = _Convolution(channels=num_channels)
        self.conv = conv

        scan = None
        try:
            scan = _Scanning(dim=num_channels, conv_mode=conv_mode, resdiual=False, act="silu")
        except TypeError:
            scan = _Scanning(dim=num_channels, conv_mode=conv_mode)
        self.scan = scan

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,C,H,W]
        x_conv = self.conv(x)
        x_scan = self.scan(x_conv)
        return x + x_scan

class LMOForGas(nn.Module):
    """
    Predict concentration and optional source logits from gridded features.
    Accept a frame [B,C,H,W] or a sequence [B,T,C,H,W].
    """
    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 1,
        img_size: int | tuple[int, int] = 128,
        embed_dim: int = 64,
        depth: int = 6,
        conv_mode: str = "orignal_dinner",
        add_src_head: bool = True,
    ):
        super().__init__()
        if isinstance(img_size, int):
            H = W = img_size
        else:
            H, W = img_size

        self.lift = nn.Conv2d(in_channels, embed_dim, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList([
            _LMOBlock_NoDC(embed_dim, conv_size=H, conv_mode=conv_mode) for _ in range(depth)
        ])
        self.project = nn.Conv2d(embed_dim, out_channels, kernel_size=3, padding=1)

        self.src_head = None
        if add_src_head:
            mid = max(embed_dim // 2, 32)
            self.src_head = nn.Sequential(
                nn.Conv2d(embed_dim, mid, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(mid, 1, kernel_size=1),
            )

    def forward(self, x: torch.Tensor, obs_pos=None, obs_val=None, obs_mask=None) -> dict:
        is_5d = x.dim() == 5

        if not is_5d:
            x = x.float()
            h = self.lift(x)
            for blk in self.blocks:
                h = blk(h)
            pred_c = self.project(h)
            pred_src_logit = self.src_head(h) if self.src_head is not None else None
            return {"pred_c": pred_c, "pred_src_logit": pred_src_logit}

        B, T, C, H, W = x.shape
        x = x.float()

        pred_c_list = []
        pred_src_list = []

        # Apply the same spatial operator to each frame.
        for t in range(T):
            x_t = x[:, t, ...]
            h_t = self.lift(x_t)

            for blk in self.blocks:
                h_t = blk(h_t)

            pred_c_t = self.project(h_t)
            pred_c_list.append(pred_c_t)

            if self.src_head is not None:
                pred_src_list.append(self.src_head(h_t))

        pred_c = torch.stack(pred_c_list, dim=1)
        pred_src_logit = torch.stack(pred_src_list, dim=1) if self.src_head is not None else None

        return {"pred_c": pred_c, "pred_src_logit": pred_src_logit}

    def num_params(self, trainable_only: bool = True) -> int:
        ps = (p for p in self.parameters() if p.requires_grad) if trainable_only else self.parameters()
        return sum(p.numel() for p in ps)

__all__ = ["LMOForGas"]
