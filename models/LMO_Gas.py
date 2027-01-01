"""LMO gas-field adapter using convolution and scanning without MRI data consistency."""

from __future__ import annotations
import sys
from pathlib import Path
import torch
import torch.nn as nn

# -------------------- 固定路径导入 third_party/LMO_v2/models/lmo.py --------------------
_REPO_ROOT = Path(__file__).resolve().parents[1]
# 确保项目根在 sys.path（以便 lmo.py 内部能 import training.filtered_networks 等）
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_LMO_MODELS_DIR = _REPO_ROOT / "third_party" / "LMO_v2" / "models"
if not _LMO_MODELS_DIR.exists():
    raise ImportError(f"[LMO_Gas] 未找到 {_LMO_MODELS_DIR} ，请确认 LMO_v2 放在 third_party 下。")
if str(_LMO_MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(_LMO_MODELS_DIR))

# 直接从 lmo.py 导入（LMO_v2/models/lmo.py）
try:
    from lmo import Convolution as _Convolution, Scanning as _Scanning
except Exception as e:
    raise ImportError(
        "[LMO_Gas] 无法从 third_party/LMO_v2/models/lmo.py 导入 Convolution/Scanning。\n"
        "请打开该文件确认类名是否为 Convolution / Scanning；若不同，把本文件中 _Convolution/_Scanning 的别名改成实际类名。\n"
        f"原始错误：{repr(e)}"
    )

# -------------------------- 基础块：去掉 MRI 的 DC 层 --------------------------
class _LMOBlock_NoDC(nn.Module):
    """
    LMO 的 BasicBlock 去掉 MRI 的数据一致性（DC）层：
    alias-free Convolution → Scanning(SSM核) → 残差
    """
    def __init__(self, num_channels: int, conv_size: int, conv_mode: str = "orignal_dinner"):
        super().__init__()
        # Convolution 不同实现的构造签名可能有差异，这里做两次尝试
        conv = None
        try:
            conv = _Convolution(channels=num_channels, size=conv_size, activation="cno_lrelu")
        except TypeError:
            # 兜底：有的实现没有 size/activation
            conv = _Convolution(channels=num_channels)
        self.conv = conv

        # Scanning 的构造也做两次尝试
        scan = None
        try:
            scan = _Scanning(dim=num_channels, conv_mode=conv_mode, resdiual=False, act="silu")
        except TypeError:
            scan = _Scanning(dim=num_channels, conv_mode=conv_mode)
        self.scan = scan

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,C,H,W]
        x_conv = self.conv(x)         # alias-free 局部卷积
        x_scan = self.scan(x_conv)    # 全局扫描核（Mamba）
        return x + x_scan             # 残差

# ------------------------------ 顶层模型（与你管线对齐） ------------------------------
class LMOForGas(nn.Module):
    """
    作为 STE 的基线模型：
    - 输入：x = [B, in_channels, H, W]（obs_pos/obs_val/obs_mask 被忽略，保持接口一致）
    - 输出：{'pred_c': [B,1,H,W], 'pred_src_logit': [B,1,H,W] (可选)}
    - 结构：Lift → depth×(_LMOBlock_NoDC) → Project；无 MRI 的 DC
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
        # 建议 FP32（LMO 的扫描核/alias-free 激活对 AMP 较敏感）
        is_5d = x.dim() == 5

        if not is_5d:
            # 兼容单帧的旧逻辑
            x = x.float()
            h = self.lift(x)
            for blk in self.blocks:
                h = blk(h)
            pred_c = self.project(h)
            pred_src_logit = self.src_head(h) if self.src_head is not None else None
            return {"pred_c": pred_c, "pred_src_logit": pred_src_logit}

        # 逐帧计算以限制峰值显存。
        B, T, C, H, W = x.shape
        x = x.float()

        pred_c_list = []
        pred_src_list = []

        # 循环按帧处理，将显存峰值降低为原来的 1/T
        for t in range(T):
            x_t = x[:, t, ...]
            h_t = self.lift(x_t)

            for blk in self.blocks:
                h_t = blk(h_t)

            pred_c_t = self.project(h_t)
            pred_c_list.append(pred_c_t)

            if self.src_head is not None:
                pred_src_list.append(self.src_head(h_t))

        # 沿时间维度拼接回去
        pred_c = torch.stack(pred_c_list, dim=1)
        pred_src_logit = torch.stack(pred_src_list, dim=1) if self.src_head is not None else None

        return {"pred_c": pred_c, "pred_src_logit": pred_src_logit}

    def num_params(self, trainable_only: bool = True) -> int:
        ps = (p for p in self.parameters() if p.requires_grad) if trainable_only else self.parameters()
        return sum(p.numel() for p in ps)

__all__ = ["LMOForGas"]
