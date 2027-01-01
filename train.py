import os, sys, time, argparse, random, math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm

from datasets.gas import build_loaders
from datasets.splits import check_partition
from models.registry import build_model as build_model_orig
from models.diffusion_prior import load_prior
from models.lno_fusion import _match_feat_dim

def format_duration(seconds):
    """Format elapsed/ETA seconds for compact progress messages."""
    seconds = max(0, int(round(float(seconds))))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:d}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes:d}m{secs:02d}s"
    return f"{secs:d}s"


# -------------------------------------------------
# 复现性
# -------------------------------------------------
def seed_all(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# -------------------------------------------------
# 指标
# -------------------------------------------------
def rel_l1_percent(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    eps: float = 1e-8,
    threshold: float | None = None,
) -> float:
    if threshold is not None:
        mask = y_true > threshold
        if not mask.any():
            return float("nan")
        y_pred = y_pred[mask]
        y_true = y_true[mask]
    num = torch.mean(torch.abs(y_pred - y_true))
    den = torch.mean(torch.abs(y_true)) + eps
    return (num / den * 100.0).item()


def masked_mean(value: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    mask = mask.to(dtype=value.dtype)
    return torch.sum(value * mask) / (torch.sum(mask) + eps)


def masked_rmse(y_pred: torch.Tensor, y_true: torch.Tensor, threshold: float) -> float:
    mask = y_true > threshold
    if not mask.any():
        return float("nan")
    return torch.sqrt(torch.mean((y_pred[mask] - y_true[mask]) ** 2)).item()


def masked_mae(y_pred: torch.Tensor, y_true: torch.Tensor, threshold: float) -> float:
    mask = y_true > threshold
    if not mask.any():
        return float("nan")
    return torch.mean(torch.abs(y_pred[mask] - y_true[mask])).item()


def quality_selection_score(
    rmse: float,
    mae: float,
    grad_rmse: float,
    ssim: float,
    rmse_anchor: float,
    mae_anchor: float,
    grad_rmse_anchor: float,
    ssim_anchor: float,
) -> float:
    rmse_anchor = max(rmse_anchor, 1e-12)
    mae_anchor = max(mae_anchor, 1e-12)
    grad_rmse_anchor = max(grad_rmse_anchor, 1e-12)
    ssim_gap_anchor = max(1.0 - float(ssim_anchor), 1e-8)
    return (
        rmse / rmse_anchor
        + mae / mae_anchor
        + grad_rmse / grad_rmse_anchor
        + (1.0 - ssim) / ssim_gap_anchor
    ) / 4.0


def beats_quality_reference(
    rmse: float,
    mae: float,
    grad_rmse: float,
    ssim: float,
    rmse_ref: float | None,
    mae_ref: float | None,
    grad_rmse_ref: float | None,
    ssim_ref: float | None,
) -> bool:
    if rmse_ref is None or mae_ref is None or grad_rmse_ref is None or ssim_ref is None:
        return False
    return (
        rmse < rmse_ref
        and mae < mae_ref
        and grad_rmse < grad_rmse_ref
        and ssim > ssim_ref
    )


def sparse_observation_l1(pred_c: torch.Tensor, obs_pos_norm: torch.Tensor,
                          val_seq: torch.Tensor, obs_mask: torch.Tensor) -> torch.Tensor:
    if pred_c.dim() != 5 or obs_pos_norm is None or val_seq is None or obs_mask is None:
        return torch.zeros((), device=pred_c.device, dtype=pred_c.dtype)

    B, T, _, H, W = pred_c.shape
    losses = []
    for b in range(B):
        valid = obs_mask[b].bool()
        if not valid.any():
            continue
        xs = torch.round(obs_pos_norm[b, valid, 0] * max(1, W - 1)).long().clamp(0, W - 1)
        ys = torch.round(obs_pos_norm[b, valid, 1] * max(1, H - 1)).long().clamp(0, H - 1)
        pred_obs = pred_c[b, :, 0][:, ys, xs]
        target_obs = val_seq[b, :T, valid, 0].to(dtype=pred_obs.dtype)
        losses.append(torch.mean(torch.abs(pred_obs - target_obs)))

    if not losses:
        return torch.zeros((), device=pred_c.device, dtype=pred_c.dtype)
    return torch.stack(losses).mean()

# -------------------------------------------------
# 物理约束损失 (Physics-Informed PDE Loss)
# -------------------------------------------------
class PhysicsLoss(nn.Module):
    """Advection-diffusion residual with fixed diffusivity."""
    def __init__(self, dx: float = 0.5, dy: float = 0.5, dt: float = 0.5, D: float = 0.5):
        super().__init__()
        self.dx = dx
        self.dy = dy
        self.dt = dt
        if min(dx, dy, dt) <= 0 or D < 0 or not all(math.isfinite(v) for v in (dx, dy, dt, D)):
            raise ValueError("Expected positive grid/time steps and nonnegative diffusivity")
        self.D = D

        laplace_kernel = torch.tensor([
            [0.0, 1.0 / (dy**2), 0.0],
            [1.0 / (dx**2), -(2.0/(dx**2) + 2.0/(dy**2)), 1.0 / (dx**2)],
            [0.0, 1.0 / (dy**2), 0.0]
        ], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("laplace_kernel", laplace_kernel)

        grad_x_kernel = torch.tensor([[0.,0.,0.], [-1.,0.,1.], [0.,0.,0.]], dtype=torch.float32).view(1, 1, 3, 3) / (2.0 * self.dx)
        self.register_buffer("grad_x_kernel", grad_x_kernel)

        grad_y_kernel = torch.tensor([[0.,-1.,0.], [0.,0.,0.], [0.,1.,0.]], dtype=torch.float32).view(1, 1, 3, 3) / (2.0 * self.dy)
        self.register_buffer("grad_y_kernel", grad_y_kernel)

    def forward(self, c_seq, u_seq, v_seq, source_mask):
        B, T, C, H, W = c_seq.shape
        if C != 1 or T < 2:
            raise ValueError("Physics loss requires at least two single-channel frames")
        if u_seq.dim() == 2:
            u_seq = u_seq.view(B, T, 1, 1, 1)
            v_seq = v_seq.view(B, T, 1, 1, 1)

        smooth_kernel = torch.tensor([[1, 2, 1],
                                      [2, 4, 2],
                                      [1, 2, 1]], dtype=torch.float32, device=c_seq.device) / 16.0
        smooth_kernel = smooth_kernel.view(1, 1, 3, 3)

        c_seq_flat = c_seq.reshape(B * T, 1, H, W)
        c_seq_pad = F.pad(c_seq_flat, (1, 1, 1, 1), mode='replicate')
        c_seq_smooth = F.conv2d(c_seq_pad, smooth_kernel)
        c_seq_clean = c_seq_smooth.view(B, T, 1, H, W)

        c_curr = c_seq_clean[:, 1:, ...]
        c_prev = c_seq_clean[:, :-1, ...]

        dc_dt = (c_curr - c_prev) / self.dt

        T_calc = T - 1
        c_curr_flat = c_curr.reshape(B * T_calc, 1, H, W)
        c_curr_pad = F.pad(c_curr_flat, (1, 1, 1, 1), mode='replicate')

        laplace_c_flat = F.conv2d(c_curr_pad, self.laplace_kernel, padding=0)
        dc_dx_flat = F.conv2d(c_curr_pad, self.grad_x_kernel, padding=0)
        dc_dy_flat = F.conv2d(c_curr_pad, self.grad_y_kernel, padding=0)

        laplace_c = laplace_c_flat.view(B, T_calc, 1, H, W)
        dc_dx = dc_dx_flat.view(B, T_calc, 1, H, W)
        dc_dy = dc_dy_flat.view(B, T_calc, 1, H, W)

        diffusion = self.D * laplace_c

        advection = u_seq[:, 1:, ...] * dc_dx + v_seq[:, 1:, ...] * dc_dy
        residual = dc_dt - diffusion + advection

        if source_mask.dim() == 3:
            valid_pde_mask = 1.0 - source_mask[:, None, None, :, :]
        elif source_mask.dim() == 4:
            valid_pde_mask = 1.0 - source_mask[:, None, :, :, :]
        elif source_mask.dim() == 5:
            if source_mask.shape[1] == T:
                source_mask = source_mask[:, 1:]
            if source_mask.shape[1] not in (1, T - 1):
                raise ValueError("Source mask must be static or match the residual time steps")
            valid_pde_mask = 1.0 - source_mask
        else:
            raise ValueError(f"Unexpected source_mask shape: {tuple(source_mask.shape)}")
        loss_pde = torch.mean((residual * valid_pde_mask) ** 2)

        return loss_pde

# 兼容不同模型输出（单/双头，支持时序5D与静态4D）
def split_heads_from_output(out):
    pred_c, pred_src = None, None
    src_is_logit = False

    # 步骤 1：从字典中精准提取 Tensor
    if isinstance(out, dict):
        pred_c = out.get("pred_c", None)

        if "pred_src_logit" in out:
            pred_src = out["pred_src_logit"]
            src_is_logit = True
        elif "pred_src" in out:
            pred_src = out["pred_src"]
            src_is_logit = False

        return pred_c, pred_src, out, src_is_logit

    # 步骤 2：如果模型没有返回字典，而是直接返回了一坨张量
    elif torch.is_tensor(out):
        t = out

        # 处理 5D 时空张量 (Batch, Time, Channel, H, W)
        if t.dim() == 5:
            pred_c = t[:, :, :1]            # 切下 Channel 0 作为浓度场
            if t.size(2) >= 2:
                pred_src = t[:, :, 1:2]     # 切下 Channel 1 作为源项

        # 处理 4D 静态张量 (Batch, Channel, H, W)
        elif t.dim() == 4:
            pred_c = t[:, :1]               # 切下 Channel 0
            if t.size(1) >= 2:
                pred_src = t[:, 1:2]        # 切下 Channel 1

        else:
            pred_c = t

        return pred_c, pred_src, out, src_is_logit

    else:
        return None, None, out, src_is_logit

def pick_targets_from_y(y: torch.Tensor, want_src: bool):
    """
    智能提取目标值：兼容旧的 3D/4D 静态张量，以及新的 5D 时空序列张量
    """
    #处理 5D 时空序列 (B, T, C, H, W)
    if y.dim() == 5:
        y_c = y[:, :, :1]  # 提取浓度通道
        y_src = y[:, :, 1:2] if want_src and y.size(2) >= 2 else None

    # 处理旧的 4D 静态张量 (B, C, H, W)
    elif y.dim() == 4 and y.size(1) >= 2:
        y_c = y[:, :1]
        y_src = y[:, 1:2] if want_src else None

    # 处理旧的 3D 或单通道 4D 静态张量
    else:
        y_c = y if y.dim() == 4 else y.unsqueeze(1)
        y_src = None

    return y_c.contiguous(), (y_src.contiguous() if y_src is not None else None)

def activate_concentration(raw: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "sigmoid":
        return torch.sigmoid(raw)
    if mode == "softplus":
        return F.softplus(raw)
    if mode == "identity":
        return raw
    raise ValueError(f"Unknown concentration activation: {mode}")


def evaluation_concentration(raw: torch.Tensor, mode: str) -> torch.Tensor:
    """Map the model output to the normalized range used by the simulation targets."""
    if not torch.isfinite(raw).all():
        raise FloatingPointError("Nonfinite concentration prediction")
    return activate_concentration(raw, mode).clamp(0.0, 1.0)


def source_centers(source_mask):
    """Centroid of the annotated source region in pixel coordinates."""
    if source_mask.ndim == 3:
        source_mask = source_mask[:, None]
    if source_mask.ndim != 4 or source_mask.size(1) != 1:
        raise ValueError("Expected a static source mask [B,1,H,W]")
    weights = source_mask.detach().float()[:, 0]
    if not torch.isfinite(weights).all() or weights.lt(0).any() or weights.gt(1).any():
        raise ValueError("Source mask must contain finite weights in [0,1]")
    h, w = weights.shape[-2:]
    y = torch.arange(h, device=weights.device, dtype=torch.float32)
    x = torch.arange(w, device=weights.device, dtype=torch.float32)
    mass = weights.sum(dim=(1, 2))
    valid = mass > 0
    divisor = torch.where(valid, mass, 1.0)
    cy = (weights.sum(2) * y).sum(1) / divisor
    cx = (weights.sum(1) * x).sum(1) / divisor
    return cy, cx, valid


def make_src_heatmap(source_mask, sigma_pix=6.0):
    if not math.isfinite(sigma_pix) or sigma_pix <= 0:
        raise ValueError("Source sigma must be finite and positive")
    cy, cx, valid = source_centers(source_mask)
    h, w = source_mask.shape[-2:]
    yy = torch.arange(h, device=source_mask.device).view(1, h, 1)
    xx = torch.arange(w, device=source_mask.device).view(1, 1, w)
    r2 = (yy - cy[:, None, None]).square() + (xx - cx[:, None, None]).square()
    heat = torch.exp(-0.5 * (r2 - r2.amin((1, 2), keepdim=True)) / sigma_pix**2)
    return (heat * valid[:, None, None]).unsqueeze(1)


def source_loss(pred, is_logit, source_mask, sigma):
    if source_mask is None:
        raise ValueError("Source supervision requires source_mask")
    heat = make_src_heatmap(source_mask, sigma)
    valid = heat.flatten(1).any(1)
    if pred.ndim == 5:
        heat = heat[:, None].expand(-1, pred.shape[1], -1, -1, -1)
    logits = pred if is_logit else torch.logit(pred.float().clamp(1e-4, 1 - 1e-4))
    loss = F.binary_cross_entropy_with_logits(
        logits.clamp(-20, 20), heat, pos_weight=heat.new_tensor([400.0]), reduction="none",
    )
    return (loss.flatten(1).mean(1) * valid).sum() / valid.sum().clamp_min(1)


def source_metrics(pred, is_logit, source_mask, sigma):
    if source_mask is None:
        return [], []
    if pred.ndim == 5:
        pred = pred[:, -1]
    logits = pred if is_logit else torch.logit(pred.float().clamp(1e-4, 1 - 1e-4))
    heat = make_src_heatmap(source_mask, sigma)
    valid = heat.flatten(1).any(1)
    loss = F.binary_cross_entropy_with_logits(logits, heat, reduction="none").flatten(1).mean(1)
    distances = source_distances(logits, source_mask)
    return loss[valid].tolist(), distances.tolist()


# -------------------------------------------------
# 模型构建（兼容原 registry；可选 lmo_lno/lmo_modular）
# -------------------------------------------------
def build_model(algo: str, in_ch: int, out_ch: int, grid_size: int, arch: dict, device):
    algo_l = algo.lower()
    if algo_l in ("lmo_lno", "lmo_with_lno", "lmo_modular"):
        from models.lmo_modular import Temporal_LMO_Modular
        embed_dim = arch.get("embed_dim", 64)
        depth     = arch.get("depth", 8)
        conv_name = arch.get("conv_integration", "dw_sep")
        lno_mode  = arch.get("lno_mode", "attn")
        obs_dim   = arch.get("obs_val_in_dim", 3)
        use_lno   = (algo_l != "lmo_modular")

        # 使用我们的时空模型
        model = Temporal_LMO_Modular(
            in_ch=in_ch, out_ch=max(2, out_ch), grid_size=grid_size,
            embed_dim=embed_dim, depth=depth, conv_integration_name=conv_name,
            use_lno=use_lno, lno_mode=lno_mode, obs_val_in_dim=obs_dim
        ).to(device)
        return model
    return build_model_orig(algo, in_ch, out_ch, grid_size, arch, device)

# -------------------------------------------------
# AMP 辅助
# -------------------------------------------------
class AmpHelper:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled and torch.cuda.is_available()
        if self.enabled:
            self.scaler = (torch.amp.GradScaler("cuda") if hasattr(torch.amp, "GradScaler")
                           else torch.cuda.amp.GradScaler())

    def autocast(self):
        return torch.autocast(device_type="cuda", enabled=self.enabled)

    def backward_only(self, loss):
        if self.enabled:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

    def step(self, optimizer, parameters=None, max_grad_norm: float | None = None):
        # Gradient clipping consumes iterators; keep the same tensors for the finite check.
        if parameters is not None:
            parameters = tuple(parameters)
        if self.enabled:
            if max_grad_norm is not None and parameters is not None:
                self.scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm)
            self.scaler.step(optimizer)
            self.scaler.update()
        else:
            if max_grad_norm is not None and parameters is not None:
                torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm)
            valid_grads = True
            if parameters is not None:
                for p in parameters:
                    if p.grad is not None and not torch.isfinite(p.grad).all():
                        valid_grads = False
                        break

            if valid_grads:
                optimizer.step()
            else:
                raise FloatingPointError("Nonfinite gradients in FP32 step")

    def backward(self, loss, optimizer, parameters=None, max_grad_norm: float | None = None):
        self.backward_only(loss)
        self.step(optimizer, parameters=parameters, max_grad_norm=max_grad_norm)

# -------------------------------------------------
# 统一前向（支持时序数据 + 物理参数提取）
# -------------------------------------------------
def prepare_temporal_inputs(batch, device, need_obs_dim: int = 3):
    """复用原输入组装，供训练及观测就绪后的软件链路计时。"""
    if len(batch) != 7:
        raise ValueError("Temporal input preparation requires the original seven-field batch")
    if isinstance(need_obs_dim, bool) or not isinstance(need_obs_dim, int) or need_obs_dim < 1:
        raise ValueError(f"Invalid observation feature width: {need_obs_dim!r}")
    conc_seq, obs_pos, val_seq, wu, wv, src_mask, obs_mask = [
        t.to(device, non_blocking=True) if torch.is_tensor(t) else t for t in batch
    ]
    if conc_seq.ndim != 5 or conc_seq.shape[2] != 1 or val_seq.ndim != 4:
        raise ValueError("Expected concentration [B,T,1,H,W] and observations [B,T,N,C]")
    B, T, maxN, _ = val_seq.shape
    if (tuple(conc_seq.shape[:2]) != (B,T) or tuple(obs_pos.shape) != (B,maxN,2)
            or tuple(obs_mask.shape) != (B,maxN) or tuple(wu.shape) != (B,T)
            or tuple(wv.shape) != (B,T)):
        raise ValueError("Temporal batch dimensions disagree across concentration, sensors, mask or wind")
    _, _, H, W = conc_seq[:, 0, ...].shape

    # 坐标归一化 [0, 1] 供 LNO 计算距离
    obs_pos_norm = obs_pos.clone()
    obs_pos_norm[..., 0] = obs_pos[..., 0] / max(1, W - 1)
    obs_pos_norm[..., 1] = obs_pos[..., 1] / max(1, H - 1)

    # 1. 初始化通道 0 (Mask) 和 通道 1 (Sensor Values)
    mask_grid = torch.zeros(B, 1, H, W, device=device)
    val_grid_seq = torch.zeros(B, T, 1, H, W, device=device)

    for b in range(B):
        valid_idx = obs_mask[b].bool() # 确保是布尔索引
        pos_b = obs_pos[b][valid_idx]
        if pos_b.numel() > 0:
            xs = pos_b[:, 0].clamp(0, W - 1).long()
            ys = pos_b[:, 1].clamp(0, H - 1).long()

            # 门控掩码：仅在有传感器的地方标 1
            mask_grid[b, 0, ys, xs] = 1.0

            # 稀疏观测值注入网格
            val_grid_seq[b, :, 0][:, ys, xs] = val_seq[b, :, :, 0][:, valid_idx]

    mask_grid_seq = mask_grid.unsqueeze(1).expand(-1, T, -1, -1, -1)
    u_grid_seq = wu.view(B, T, 1, 1, 1).expand(-1, -1, 1, H, W)
    v_grid_seq = wv.view(B, T, 1, 1, 1).expand(-1, -1, 1, H, W)

    # 输入通道依次为观测掩码、浓度、两维风速。
    x_seq = torch.cat([mask_grid_seq, val_grid_seq, u_grid_seq, v_grid_seq], dim=2).float()

    val_seq = _match_feat_dim(val_seq, need_obs_dim).float()
    if val_seq.shape[-1] != need_obs_dim:
        raise ValueError(f"Observation feature adaptation failed: expected {need_obs_dim}, got {val_seq.shape[-1]}")
    return x_seq, obs_pos_norm, val_seq, obs_mask, conc_seq, wu, wv, src_mask


def forward_model(model, batch, device, need_obs_dim: int = 3, print_obs_debug: bool = False):
    projection = getattr(model, "obs_val_mlp", None)
    if projection is not None and getattr(projection[0], "in_features", need_obs_dim) != need_obs_dim:
        raise ValueError(f"Observation width mismatch: configuration={need_obs_dim}, model={projection[0].in_features}; use the matching model configuration")
    if len(batch) == 7:
        x_seq, obs_pos_norm, val_seq, obs_mask, conc_seq, wu, wv, src_mask = prepare_temporal_inputs(
            batch, device, need_obs_dim)

        if hasattr(model, "forward"):
            raw_out = model(x_seq, obs_pos_norm, val_seq, obs_mask)
        else:
            raw_out = model(x_seq)

        pred_c, pred_src, _, src_is_logit = split_heads_from_output(raw_out)
        return pred_c, pred_src, src_is_logit, conc_seq, (obs_pos_norm, val_seq, obs_mask), wu, wv, src_mask
    else:
        x, y, obs_pos, obs_val, obs_mask = [t.to(device) for t in batch]
        x = x.float().to(memory_format=torch.channels_last); y = y.float()
        obs_val = _match_feat_dim(obs_val, need_obs_dim).float()

        # 兼容静态模式的坐标归一化
        _, _, H, W = x.shape
        obs_pos_norm = obs_pos.clone()
        obs_pos_norm[..., 0] = obs_pos[..., 0] / max(1, W - 1)
        obs_pos_norm[..., 1] = obs_pos[..., 1] / max(1, H - 1)

        raw_out = model(x, obs_pos_norm, obs_val, obs_mask) if hasattr(model, "forward") else model(x)
        pred_c, pred_src, _, src_is_logit = split_heads_from_output(raw_out)
        return pred_c, pred_src, src_is_logit, y, (obs_pos_norm, obs_val, obs_mask), None, None, None

def get_current_lr(optimizer: torch.optim.Optimizer):
    for group in optimizer.param_groups:
        if "lr" in group:
            return group["lr"]
    return None

# -------------------------------------------------
# 训练/验证
# -------------------------------------------------
# 修改函数签名（加上最后两个参数）
def train_one_epoch(model, loader, opt, loss_fn, device, amp: AmpHelper,
                    show_progress: bool = False, epoch: int | None = None, epochs: int | None = None,
                    supervise_src: bool = True, src_loss_w: float = 1.0, need_obs_dim: int = 3,
                    src_gauss_sigma: float = 6.0, max_grad_norm: float | None = 1.0,
                    physics_criterion=None, pde_weight: float = 0.0,
                    diffusion_unet=None, noise_scheduler=None, diff_weight: float = 0.0,
                    c_activation: str = "identity", tv_weight: float = 0.0,
                    detail_grad_weight: float = 0.05, edge_weight: float = 1.0,
                    range_weight: float = 0.1, active_threshold: float = 0.005,
                    high_threshold: float = 0.02, active_grad_weight: float = 0.0,
                    laplacian_weight: float = 0.0, high_conc_weight: float = 0.0,
                    loss_all_weight: float = 0.35, loss_active_weight: float = 0.65,
                    loss_high_weight: float = 0.05, obs_consistency_weight: float = 0.0,
                    grad_accum_steps: int = 1, extra_regularizer=None,
                    extra_weight: float = 0.0, step_callback=None,
                    initial_stats=None, strict_finite: bool = True, loss_scale_fn=None,
                    timing=None):
    model.train()
    grad_accum_steps = max(1, int(grad_accum_steps))
    tracked_totals = {
        "main": 0.0,
        "data": 0.0,
        "pde_raw": 0.0,
        "pde_weighted": 0.0,
        "diff_raw": 0.0,
        "diff_weighted": 0.0,
        "extra_raw": 0.0,
        "extra_weighted": 0.0,
        "total": 0.0,
    }
    count_main = 0
    total_src, count_src = 0.0, 0
    if initial_stats is not None:
        tracked_totals.update(initial_stats["tracked_totals"])
        count_main = initial_stats["count_main"]
        total_src, count_src = initial_stats["total_src"], initial_stats["count_src"]
    iterator = tqdm(loader, desc=f"Train {epoch}/{epochs}" if (show_progress and epoch and epochs) else "Train",
                    dynamic_ncols=True, leave=False) if show_progress else loader
    opt.zero_grad(set_to_none=True)
    for batch_idx, batch in enumerate(iterator):
        if timing:
            timing.begin(batch_idx)
        augmentation_scale = getattr(batch, "metadata", {}).get("amplitude_factor")
        if augmentation_scale is None:
            augmentation_scale = torch.ones(len(batch[0]), device=device)
        else:
            augmentation_scale = augmentation_scale.to(device=device, dtype=torch.float32)
        if augmentation_scale.shape != (len(batch[0]),) or not torch.isfinite(augmentation_scale).all() or (augmentation_scale <= 0).any():
            raise ValueError("Invalid explicit augmentation amplitude metadata")
        with amp.autocast():
            pred_c, pred_src, src_is_logit, y, obs_meta, wu, wv, src_mask = forward_model(model, batch, device, need_obs_dim=need_obs_dim)
            if timing:
                timing.mark(1)
            y_c, _ = pick_targets_from_y(y, want_src=False)

            if pred_c is not None:
                pred_c = activate_concentration(pred_c, c_activation)

            # 1. 主干浓度损失
            abs_err = torch.abs(pred_c - y_c)
            active_mask = y_c > active_threshold
            high_mask = y_c > high_threshold
            loss_all = torch.mean(abs_err)
            loss_active = masked_mean(abs_err, active_mask)
            loss_high = masked_mean(abs_err, high_mask)
            loss_main = (
                loss_all_weight * loss_all
                + loss_active_weight * loss_active
                + loss_high_weight * loss_high
            )

            obs_pos_norm, obs_val_seq, obs_mask = obs_meta
            obs_consistency_loss = (sparse_observation_l1(pred_c, obs_pos_norm, obs_val_seq, obs_mask)
                                    if obs_consistency_weight != 0 else pred_c.new_zeros(()))

            # ---------------------------------------------------------
            # 3.全变分平滑损失
            # ---------------------------------------------------------
            diff_h = torch.abs(pred_c[:, :, :, 1:, :] - pred_c[:, :, :, :-1, :])
            diff_w = torch.abs(pred_c[:, :, :, :, 1:] - pred_c[:, :, :, :, :-1])
            tv_loss = torch.mean(diff_h) + torch.mean(diff_w)

            pred_dx = pred_c[..., :, 1:] - pred_c[..., :, :-1]
            pred_dy = pred_c[..., 1:, :] - pred_c[..., :-1, :]
            targ_dx = y_c[..., :, 1:] - y_c[..., :, :-1]
            targ_dy = y_c[..., 1:, :] - y_c[..., :-1, :]
            detail_grad_loss = F.l1_loss(pred_dx, targ_dx) + F.l1_loss(pred_dy, targ_dy)

            active_x = (y_c[..., :, 1:] > active_threshold) | (y_c[..., :, :-1] > active_threshold)
            active_y = (y_c[..., 1:, :] > active_threshold) | (y_c[..., :-1, :] > active_threshold)
            active_grad_loss = (
                masked_mean(torch.abs(pred_dx - targ_dx), active_x)
                + masked_mean(torch.abs(pred_dy - targ_dy), active_y)
            )

            high_mask = y_c > high_threshold
            if high_conc_weight != 0 and high_mask.any():
                high_conc_loss = torch.mean(torch.abs(pred_c[high_mask] - y_c[high_mask]))
            else:
                high_conc_loss = torch.zeros((), device=device, dtype=pred_c.dtype)

            pred_lap = (
                pred_c[..., 1:-1, 2:] + pred_c[..., 1:-1, :-2]
                + pred_c[..., 2:, 1:-1] + pred_c[..., :-2, 1:-1]
                - 4.0 * pred_c[..., 1:-1, 1:-1]
            )
            targ_lap = (
                y_c[..., 1:-1, 2:] + y_c[..., 1:-1, :-2]
                + y_c[..., 2:, 1:-1] + y_c[..., :-2, 1:-1]
                - 4.0 * y_c[..., 1:-1, 1:-1]
            )
            lap_mask = y_c[..., 1:-1, 1:-1] > active_threshold
            laplacian_loss = masked_mean(torch.abs(pred_lap - targ_lap), lap_mask)

            edge_loss = (
                F.l1_loss(pred_c[..., 0, :], y_c[..., 0, :])
                + F.l1_loss(pred_c[..., -1, :], y_c[..., -1, :])
                + F.l1_loss(pred_c[..., :, 0], y_c[..., :, 0])
                + F.l1_loss(pred_c[..., :, -1], y_c[..., :, -1])
            )
            upper_bound = augmentation_scale.view(-1, *([1] * (pred_c.ndim-1)))
            range_loss = torch.mean(F.relu(-pred_c).pow(2) + F.relu(pred_c - upper_bound).pow(2))

            src_loss_val = None
            if supervise_src and pred_src is not None and src_loss_w != 0:
                src_loss_val = source_loss(pred_src, src_is_logit, src_mask, src_gauss_sigma)

            # 3. 物理约束损失
            pde_loss_val = torch.zeros((), device=device, dtype=pred_c.dtype)
            if physics_criterion is not None and pde_weight > 0 and wu is not None:
                pde_loss_val = physics_criterion(pred_c, wu, wv, src_mask)

            # ---------------------------------------------------------
            # Diffusion prior: noise prediction and reverse mapping.
            # ---------------------------------------------------------
            diff_loss_val = torch.tensor(0.0, device=device)
            if diff_weight > 0 and diffusion_unet is not None and noise_scheduler is not None:
                _B, _T, _, _H, _W = pred_c.shape
                y_pred_diff = pred_c.squeeze(2).contiguous()

                prior_scale = augmentation_scale.view(-1,1,1,1)
                y_pred_norm = torch.clamp(y_pred_diff / prior_scale, min=0.0, max=1.0) * 2.0 - 1.0

                # 批量独立采样 t (大小为 _B)，并扩大采样范围 [10, 300] 提供稳定梯度
                t = torch.randint(10, 301, (_B,), device=device).long()

                noise = torch.randn_like(y_pred_norm)
                y_noisy = noise_scheduler.add_noise(y_pred_norm, noise, t)

                with torch.no_grad():
                    noise_pred = diffusion_unet(y_noisy, t, return_dict=False)[0]

                    # 正确提取 alpha_bar 并 reshape 供 4D 张量广播计算
                    alpha_prod_t = noise_scheduler.alphas_cumprod[t].view(-1, 1, 1, 1)
                    sqrt_alpha_bar = alpha_prod_t.sqrt()
                    sqrt_one_minus = (1 - alpha_prod_t).sqrt()

                    # 正确的 DDPM x_0 (Pseudo-GT) 反推数学公式
                    y_refined_norm = (y_noisy - sqrt_one_minus * noise_pred) / sqrt_alpha_bar

                # Restore the concentration scale before computing the prior loss.
                y_refined = torch.clamp((y_refined_norm + 1.0) / 2.0, min=0.0, max=1.0) * prior_scale
                diff_loss_val = F.mse_loss(y_pred_diff, y_refined.detach())

            data_loss_val = loss_main + \
                   (detail_grad_weight * detail_grad_loss) + \
                   (active_grad_weight * active_grad_loss) + \
                   (laplacian_weight * laplacian_loss) + \
                   (high_conc_weight * high_conc_loss) + \
                   (edge_weight * edge_loss) + \
                   (range_weight * range_loss) + \
                   (obs_consistency_weight * obs_consistency_loss) + \
                   (tv_weight * tv_loss) + \
                   (src_loss_w * src_loss_val if src_loss_val is not None else 0.0)
            pde_weighted_val = pde_weight * pde_loss_val
            diff_weighted_val = diff_weight * diff_loss_val
            loss = data_loss_val + pde_weighted_val + diff_weighted_val
            extra_raw = torch.zeros((),device=device)
            if extra_regularizer is not None and extra_weight > 0:
                extra_raw = extra_regularizer(pred_c, y_c)
                loss = loss + extra_weight * extra_raw

            if not torch.isfinite(loss):
                if strict_finite:
                    raise FloatingPointError(f"Nonfinite training loss at epoch={epoch}, batch={batch_idx}")
                opt.zero_grad(set_to_none=True)
                print(f"[WARN] Skipping nonfinite loss: epoch={epoch}, batch={batch_idx}")
                continue

        if loss_scale_fn is not None:
            scaled_loss = loss * loss_scale_fn(batch_idx, y.size(0))
        else:
            group_start = batch_idx - batch_idx % grad_accum_steps
            group_size = min(grad_accum_steps, len(loader) - group_start)
            if getattr(loader, "batch_size", None) and not loader.drop_last:
                remaining = len(loader.sampler) - group_start * loader.batch_size
                samples = min(group_size * loader.batch_size, remaining)
                scaled_loss = loss * (y.size(0) / samples)
            else:
                scaled_loss = loss / group_size
        if timing:
            timing.mark(2)
        amp.backward_only(scaled_loss)
        if strict_finite and not amp.enabled:
            finite_gradients = [torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]
            if finite_gradients and not torch.stack(finite_gradients).all():
                raise FloatingPointError(f"Nonfinite gradient at epoch={epoch}, batch={batch_idx}")
        if timing:
            timing.mark(3)
        if (batch_idx + 1) % grad_accum_steps == 0 or (batch_idx + 1) == len(loader):
            amp.step(opt, parameters=model.parameters(), max_grad_norm=max_grad_norm)
            opt.zero_grad(set_to_none=True)
        if timing:
            timing.mark(4)

        batch_size = y.size(0)
        component_values = {
            "main": loss_main,
            "data": data_loss_val,
            "pde_raw": pde_loss_val,
            "pde_weighted": pde_weighted_val,
            "diff_raw": diff_loss_val,
            "diff_weighted": diff_weighted_val,
            "extra_raw": extra_raw,
            "extra_weighted": extra_weight * extra_raw,
            "total": loss,
        }
        # 一次传回全部标量，避免每个损失分量分别等待GPU；保留原Python累计顺序。
        packed_values=list(component_values.values())
        if src_loss_val is not None:
            packed_values.append(src_loss_val)
        host_values=torch.stack([value.detach().to(torch.float64) for value in packed_values]).cpu().tolist()
        if timing:
            timing.finish_gpu()
        for name, value in zip(component_values,host_values):
            tracked_totals[name] += value * batch_size
        count_main += batch_size
        if src_loss_val is not None:
            total_src += host_values[-1] * batch_size
            count_src += batch_size
        if step_callback is not None:
            step_callback(batch_idx + 1, len(loader), host_values[list(component_values).index("total")],
                          (batch_idx + 1) % grad_accum_steps == 0 or batch_idx + 1 == len(loader),
                          dict(tracked_totals=dict(tracked_totals), count_main=count_main,
                               total_src=total_src, count_src=count_src,
                               **({"performance": dict(timing.totals)} if timing else {})))

        if show_progress:
            avg_main = tracked_totals["main"] / max(1, count_main)
            postfix = {"train_l1": f"{avg_main:.5f}"}
            if count_src:
                avg_src = total_src / count_src
                postfix["train_src_bce"] = f"{avg_src:.5f}"
            lr = get_current_lr(opt)
            if lr is not None:
                postfix["lr"] = f"{lr:.2e}"
            iterator.set_postfix(postfix)
        if timing:
            timing.finish_step()

    stats = {name: total / max(1, count_main) for name, total in tracked_totals.items()}
    stats["src"] = total_src / count_src if count_src else float("nan")
    return stats

def compute_grad_rmse(pred, target, *, dx=1.0, dy=1.0):
    if not all(math.isfinite(step) and step > 0 for step in (dx, dy)):
        raise ValueError("dx and dy must be finite and positive")
    pred_dx = pred[..., :, 1:] - pred[..., :, :-1]
    pred_dy = pred[..., 1:, :] - pred[..., :-1, :]
    targ_dx = target[..., :, 1:] - target[..., :, :-1]
    targ_dy = target[..., 1:, :] - target[..., :-1, :]
    grad_mse = ((pred_dx - targ_dx) / dx).square().mean() + ((pred_dy - targ_dy) / dy).square().mean()
    return torch.sqrt(grad_mse).item()

def source_distances(pred_src_logits, source_mask):
    cy, cx, valid = source_centers(source_mask)
    if pred_src_logits.shape != (len(cy), 1, *source_mask.shape[-2:]):
        raise ValueError("Prediction and source mask shapes differ")
    width = pred_src_logits.shape[-1]
    index = pred_src_logits.flatten(1).argmax(1)
    return torch.hypot(index // width - cy, index % width - cx)[valid]


def compute_source_distance(pred_src_logits, source_mask):
    distances = source_distances(pred_src_logits, source_mask)
    return distances.mean().item() if distances.numel() else math.nan

def create_gaussian_window(window_size, sigma, channel, device):
    """生成 2D 高斯滑动窗口 (用于严谨版 SSIM)"""
    # 1. 生成 1D 高斯核
    gauss = torch.tensor([math.exp(-(x - window_size//2)**2 / float(2 * sigma**2)) for x in range(window_size)])
    gauss = gauss / gauss.sum()

    # 2. 扩展为 2D 并在通道维度上复制
    _1D_window = gauss.unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous().to(device)
    return window

def compute_r2(pred, target):
    """计算 R^2 决定系数 (Coefficient of Determination)"""
    # 计算真实值的均值
    target_mean = torch.mean(target)
    # 计算总平方和 (Total Sum of Squares)
    ss_tot = torch.sum((target - target_mean) ** 2)
    # 计算残差平方和 (Residual Sum of Squares)
    ss_res = torch.sum((target - pred) ** 2)
    # 增加 1e-8 防止分母为 0
    r2 = 1 - ss_res / (ss_tot + 1e-8)
    return r2.item()

def compute_rigorous_ssim(pred, target, window_size=11, sigma=1.5, data_range=1.0):
    if pred.dim() == 5:
        b, t, c, h, w = pred.shape
        pred = pred.reshape(b * t, c, h, w)
        target = target.reshape(b * t, c, h, w)
    else:
        _, c, _, _ = pred.shape

    pred = pred.float()
    target = target.float()
    window = create_gaussian_window(window_size, sigma, c, pred.device)
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2
    pad = window_size // 2

    pred_pad = F.pad(pred, (pad, pad, pad, pad), mode="reflect")
    target_pad = F.pad(target, (pad, pad, pad, pad), mode="reflect")
    mu1 = F.conv2d(pred_pad, window, groups=c)
    mu2 = F.conv2d(target_pad, window, groups=c)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(F.pad(pred * pred, (pad, pad, pad, pad), mode="reflect"), window, groups=c) - mu1_sq
    sigma2_sq = F.conv2d(F.pad(target * target, (pad, pad, pad, pad), mode="reflect"), window, groups=c) - mu2_sq
    sigma12 = F.conv2d(F.pad(pred * target, (pad, pad, pad, pad), mode="reflect"), window, groups=c) - mu1_mu2
    sigma1_sq = torch.clamp(sigma1_sq, min=0.0)
    sigma2_sq = torch.clamp(sigma2_sq, min=0.0)

    numerator = (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
    denominator = torch.clamp((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2), min=1e-12)
    ssim_map = numerator / denominator
    if not torch.isfinite(ssim_map).all():
        raise FloatingPointError("Nonfinite SSIM")
    return torch.clamp(ssim_map, min=-1.0, max=1.0).mean().item()


def compute_crop_ssim(pred, target, threshold: float = 0.005, pad: int = 10) -> float:
    """只在烟羽包围盒内计算 SSIM，避免大面积零背景把 SSIM 虚高。"""
    if pred.dim() == 5:
        b, t, c, h, w = pred.shape
        pred = pred.reshape(b * t, c, h, w)
        target = target.reshape(b * t, c, h, w)
    elif pred.dim() != 4:
        raise ValueError(f"SSIM expects 4D or 5D tensors, got {tuple(pred.shape)}")

    values = []
    for idx in range(pred.shape[0]):
        active = target[idx, 0] > threshold
        if not active.any():
            continue
        ys, xs = torch.where(active)
        y0 = max(0, int(ys.min().item()) - pad)
        y1 = min(target.shape[-2], int(ys.max().item()) + pad + 1)
        x0 = max(0, int(xs.min().item()) - pad)
        x1 = min(target.shape[-1], int(xs.max().item()) + pad + 1)
        crop_h = y1 - y0
        crop_w = x1 - x0
        if crop_h < 11 or crop_w < 11:
            continue
        values.append(
            compute_rigorous_ssim(
                pred[idx : idx + 1, :, y0:y1, x0:x1],
                target[idx : idx + 1, :, y0:y1, x0:x1],
            )
        )
    return float(sum(values) / len(values)) if values else float("nan")

def sample_metrics(
    pred_c: torch.Tensor,
    y_c: torch.Tensor,
    active_threshold: float,
    high_threshold: float,
) -> dict[str, float]:
    if pred_c.shape != y_c.shape or pred_c.shape[0] != 1:
        raise ValueError("Metrics require a single prediction and a target with matching shape")
    if not torch.isfinite(pred_c).all() or not torch.isfinite(y_c).all():
        raise FloatingPointError("Nonfinite concentration prediction or target")
    height, width = pred_c.shape[-2:]
    if min(height, width) < 2:
        raise ValueError("Gradient evaluation requires at least two points per axis")
    mse_val = F.mse_loss(pred_c, y_c).item()
    return {
        "MSE": mse_val,
        "RMSE": math.sqrt(mse_val),
        "MAE": F.l1_loss(pred_c, y_c).item(),
        "GradRMSE": compute_grad_rmse(pred_c, y_c),
        "GradRMSE_unit": compute_grad_rmse(pred_c, y_c, dx=1 / (width-1), dy=1 / (height-1)),
        "SSIM": compute_rigorous_ssim(pred_c, y_c),
        "Active_RMSE": masked_rmse(pred_c, y_c, threshold=active_threshold),
        "Active_MAE": masked_mae(pred_c, y_c, threshold=active_threshold),
        "Active_Rel_L1": rel_l1_percent(pred_c, y_c, threshold=active_threshold),
        "High_RMSE": masked_rmse(pred_c, y_c, threshold=high_threshold),
        "Crop_SSIM": compute_crop_ssim(pred_c, y_c, threshold=active_threshold),
        "R2": compute_r2(pred_c, y_c),
    }


@torch.no_grad()
def evaluate(model, loader, device, amp: AmpHelper, show_progress: bool = False, split: str = "Val",
             eval_head: str = "c", need_obs_dim: int = 3, src_gauss_sigma: float = 6.0,
             c_activation: str = "identity", active_threshold: float = 0.005,
             high_threshold: float = 0.02, batch_callback=None, strict_finite: bool = True):
    model.eval()
    mses_c, rmses_c, g_rmses_c, ssims_c, losses_s, dists_s = [], [], [], [], [], []

    maes_c, rel_l1s_c, r2s_c = [], [], []
    active_rmses_c, active_maes_c, high_rmses_c, crop_ssims_c = [], [], [], []

    iterator = tqdm(loader, desc=split, dynamic_ncols=True, leave=False) if show_progress else loader

    for batch_index, batch in enumerate(iterator):
        with amp.autocast():
            pred_c, pred_src, src_is_logit, y, _, _, _, src_mask = forward_model(model, batch, device, need_obs_dim=need_obs_dim)
            y_c, _ = pick_targets_from_y(y, want_src=False)
            if strict_finite:
                for label, tensor in (("target", y_c), ("concentration", pred_c), ("source", pred_src)):
                    if tensor is not None and not torch.isfinite(tensor).all():
                        raise FloatingPointError(f"{split} batch {batch_index + 1}: non-finite {label}")

            if pred_c is not None:
                predictions = evaluation_concentration(pred_c, c_activation)
                if predictions.shape != y_c.shape:
                    raise ValueError(f"Prediction {predictions.shape} and target {y_c.shape} differ")
                for pred, target in zip(predictions.split(1), y_c.split(1)):
                    metrics = sample_metrics(pred, target, active_threshold, high_threshold)
                    mses_c.append(metrics["MSE"])
                    rmses_c.append(metrics["RMSE"])
                    g_rmses_c.append(metrics["GradRMSE"])
                    ssims_c.append(metrics["SSIM"])
                    maes_c.append(metrics["MAE"])
                    rel_l1s_c.append(metrics["Active_Rel_L1"])
                    r2s_c.append(metrics["R2"])
                    active_rmses_c.append(metrics["Active_RMSE"])
                    active_maes_c.append(metrics["Active_MAE"])
                    high_rmses_c.append(metrics["High_RMSE"])
                    crop_ssims_c.append(metrics["Crop_SSIM"])

            if eval_head == "src" and pred_src is not None:
                losses, distances = source_metrics(pred_src, src_is_logit, src_mask, src_gauss_sigma)
                losses_s.extend(losses)
                dists_s.extend(distances)

        if show_progress and rmses_c:
            iterator.set_postfix({"RMSE": f"{(sum(rmses_c)/len(rmses_c)):.4f}", "SSIM": f"{(sum(ssims_c)/len(ssims_c)):.3f}"})
        if batch_callback is not None:
            batch_callback(batch_index + 1, len(loader))

    def avg(x):
        values = [v for v in x if isinstance(v, (int, float)) and math.isfinite(v)]
        return (sum(values) / len(values)) if values else float("nan")

    out = {"c": (
               avg(mses_c),
               avg(rmses_c),
               avg(g_rmses_c),
               avg(ssims_c),
               avg(maes_c),
               avg(active_rmses_c),
               avg(active_maes_c),
               avg(rel_l1s_c),
               avg(high_rmses_c),
               avg(crop_ssims_c),
               avg(r2s_c),
           ),
           "src": (avg(losses_s), avg(dists_s))}
    return out["src"] if eval_head == "src" else out["c"]

# -------------------------------------------------
# 主程序
# -------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", type=str, required=True,
                   choices=[
                       "mambano", "mambano_no_lno", "vanilla_mambano",
                       "lmo", "recfno", "lstm", "convlstm", "pfs",
                       "cnn", "shallow_cnn", "unet", "resnet", "fno", "deeponet", "cno",
                       "lmo_lno", "lmo_modular", "pinn",
                   ])
    p.add_argument("--grid-size", type=int, default=128)
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--training-samples", type=int, default=9000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum-steps", type=int, default=1,
                   help="梯度累积步数；显存不足时用小 batch 保持等效批量。")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--scheduler", type=str, default="cosine", choices=["cosine", "step"])
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--scheduler-step", type=int, default=10)
    p.add_argument("--scheduler-gamma", type=float, default=0.98)
    p.add_argument("--n-fourier", type=int, default=0)
    p.add_argument("--embed-dim", type=int, default=32)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--conv-integration", type=str, default="dw_sep", choices=["dw_sep", "conv3x3"])
    p.add_argument("--lno-mode", type=str, default="attn", choices=["attn", "scatter"])
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--outdir", type=str, default="runs")
    p.add_argument("--run-name", type=str, default=None,
                   help="可选：固定本次运行名称，便于批量实验定位日志和权重。")
    p.add_argument("--checkpoint-dir", type=str, default="checkpoints",
                   help="checkpoint 输出文件夹。")
    p.add_argument("--init-checkpoint", type=str, default=None,
                   help="可选：加载已有 checkpoint 作为初始化权重（仅加载 state_dict）。")
    p.add_argument("--resume", type=str, default=None,
                   help="可选：从指定的 checkpoint 恢复完整训练状态（断点续训）。")
    p.add_argument("--supervise-src", action="store_true")
    p.add_argument("--no-supervise-src", dest="supervise_src", action="store_false")
    p.set_defaults(supervise_src=True)
    p.add_argument("--src-loss-weight", type=float, default=0.05)
    # ===== 【权重与预热控制参数】 =====
    p.add_argument("--pde-weight", type=float, default=0.1, help="物理PDE损失的最终目标权重")
    p.add_argument("--pde-warmup", type=int, default=15, help="物理损失退火预热的Epoch数")
    p.add_argument("--pde-dx", type=float, default=200.0 / 127.0)
    p.add_argument("--pde-dy", type=float, default=200.0 / 127.0)
    p.add_argument("--pde-dt", type=float, default=1.0)
    p.add_argument("--pde-diffusivity", type=float, default=0.1)
    p.add_argument("--diff-weight", type=float, default=0.0)
    p.add_argument("--diff-start-epoch", type=int, default=25)
    p.add_argument("--diff-warmup-epochs", type=int, default=10)
    p.add_argument("--no-diffusion-prior", action="store_true")
    p.add_argument("--diffusion-checkpoint", type=str, default="diffusion_checkpoints/best_diffusion_prior.pth",
                   help="Diffusion Prior 预训练权重路径（仅在 diff-weight>0 且未开启 --no-diffusion-prior 时使用）。")
    p.add_argument("--c-activation", type=str, default="identity", choices=["sigmoid", "softplus", "identity"])
    p.add_argument("--tv-weight", type=float, default=0.0)
    p.add_argument("--detail-grad-weight", type=float, default=0.05)
    p.add_argument("--active-grad-weight", type=float, default=0.0)
    p.add_argument("--laplacian-weight", type=float, default=0.0)
    p.add_argument("--high-conc-weight", type=float, default=0.0)
    p.add_argument("--loss-all-weight", type=float, default=0.35)
    p.add_argument("--loss-active-weight", type=float, default=0.65)
    p.add_argument("--loss-high-weight", type=float, default=0.05)
    p.add_argument("--obs-consistency-weight", type=float, default=0.0)
    p.add_argument("--edge-weight", type=float, default=1.0)
    p.add_argument("--range-weight", type=float, default=0.1)
    p.add_argument("--active-threshold", type=float, default=0.005)
    p.add_argument("--high-threshold", type=float, default=0.02)
    p.add_argument("--best-metric", type=str, default="quality", choices=["quality", "rmse", "active_rmse", "high_rmse"])
    p.add_argument("--quality-active-weight", type=float, default=0.5,
                   help="quality 选模中 Active-RMSE 的权重（0 表示只用 RMSE/MAE/Grad-RMSE/SSIM 四项）。")
    p.add_argument("--reference-rmse", type=float, default=None,
                   help="可选：用于打印/记录的对照 RMSE（不再影响 quality 选模）。")
    p.add_argument("--reference-mae", type=float, default=None,
                   help="可选：用于打印/记录的对照 MAE（不再影响 quality 选模）。")
    p.add_argument("--reference-grad-rmse", type=float, default=None,
                   help="可选：用于打印/记录的对照 Grad-RMSE（不再影响 quality 选模）。")
    p.add_argument("--reference-ssim", type=float, default=None,
                   help="可选：用于打印/记录的对照 SSIM（不再影响 quality 选模）。")
    p.add_argument("--mambano-backbone", type=str, default="modified", choices=["stable", "modified"])
    p.add_argument("--use-gcn", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--use-scan",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否启用 MambaNO 的二维扫描模块；组合消融可用 --no-use-scan 关闭。",
    )
    p.add_argument(
        "--use-convgru",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否启用瓶颈层ConvGRU；Scan-only消融使用 --no-use-convgru。",
    )
    # ================================
    p.add_argument("--src-gauss-sigma", type=float, default=6.0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--eval-head", type=str, choices=["c", "src"], default="c")
    p.add_argument("--no-progress", action="store_true")
    p.add_argument("--force-progress", action="store_true",
                   help="即使 stdout/stderr 被总控脚本转发，也强制显示 tqdm 进度。")
    p.add_argument("--early-stop-patience", type=int, default=0)
    p.add_argument("--early-stop-min-delta", type=float, default=0.0)
    p.add_argument("--early-stop-start-epoch", type=int, default=1,
                   help="早停开始生效的 epoch（避免在 PDE/Diffusion 介入前就提前结束训练）。")
    p.add_argument("--skip-final-test", action="store_true",
                   help="仅用于超参数校准：跳过测试集评估，避免用测试集反复调参。")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--obs-val-dim", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--stride", type=int, default=1, help="滑动窗口步长(设为1的话追求极限精度)")
    p.add_argument("--seq_len", type=int, default=8, help="每次输入网络的时间步长度")
    args = p.parse_args()

    from torch.utils.tensorboard import SummaryWriter

    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.algo.lower() == "mambano" and device.type != "cuda":
        raise RuntimeError(
            "CUDA is unavailable. MambaNO/LIFT requires the CUDA selective_scan kernel; "
            "training was stopped before dataset/model initialization. Restore GPU access "
            "and rerun with --resume to reuse the latest checkpoint."
        )
    os.makedirs(args.outdir, exist_ok=True)
    run_name = args.run_name or f"{args.algo}_g{args.grid_size}_{int(time.time())}"
    log_dir = os.path.join(args.outdir, run_name)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)

    # Data
    startup_started_at = time.time()
    print(f"[Stage] preparing dataset/loaders | data={args.data_root} grid={args.grid_size}x{args.grid_size}", flush=True)
    train_loader, val_loader, test_loader = build_loaders(
        batch_size=args.batch_size, training_samples=args.training_samples,
        grid_size=args.grid_size, n_fourier=args.n_fourier, data_root=args.data_root,
        num_workers=args.num_workers,
        stride=args.stride,
        seq_len=args.seq_len
    )
    data_partition = train_loader.dataset.data_partition
    print(f"[Data] partition={data_partition}")
    print(f"[Data] train={len(train_loader.dataset)} val={len(val_loader.dataset)} test={len(test_loader.dataset)} | "
          f"batch_size={args.batch_size} -> train_steps/epoch={len(train_loader)} "
          f"| prepare_time={format_duration(time.time() - startup_started_at)}", flush=True)

    # Infer channels
    first_batch_started_at = time.time()
    print("[Stage] loading first batch and checking tensor shapes", flush=True)
    first_batch = next(iter(train_loader))
    print(f"[Stage] first batch ready | elapsed={format_duration(time.time() - first_batch_started_at)}", flush=True)
    if len(first_batch) == 7: # 如果是7元组(时序数据)
        in_ch = 4
        out_ch = 1
        max_sensors = int(first_batch[2].shape[2])
    else:
        x0, y0 = first_batch[0], first_batch[1]
        in_ch = x0.shape[1]
        out_ch = y0.shape[1] if y0.dim() == 4 else 1
        max_sensors = int(first_batch[3].shape[1])

    # Model
    arch = dict(embed_dim=args.embed_dim, depth=args.depth,
                 conv_integration=args.conv_integration, lno_mode=args.lno_mode,
                 obs_val_in_dim=args.obs_val_dim,
                 mambano_backbone=args.mambano_backbone,
                 use_gcn=args.use_gcn, use_scan=args.use_scan,
                 use_convgru=args.use_convgru,
                 max_sensors=max_sensors)
    model = build_model(args.algo, in_ch, out_ch, args.grid_size, arch, device)

    if args.init_checkpoint:
        init_path = Path(args.init_checkpoint).expanduser()
        if not init_path.exists():
            raise FileNotFoundError(f"[Init] 指定的 checkpoint 不存在: {init_path}")
        blob = torch.load(str(init_path), map_location=device)
        check_partition(blob, data_partition)
        state_dict = blob.get("state_dict", blob)
        if not isinstance(state_dict, dict):
            raise RuntimeError(f"[Init] checkpoint {init_path} 不包含 state_dict。")
        cleaned = {
            k.replace("module.", "", 1) if k.startswith("module.") else k: v
            for k, v in state_dict.items()
        }
        incompat = model.load_state_dict(cleaned, strict=False)
        missing = list(getattr(incompat, "missing_keys", []))
        unexpected = list(getattr(incompat, "unexpected_keys", []))
        if missing:
            print(f"[Init] 警告：缺失 {len(missing)} 个权重，例如 {missing[:5]}")
        if unexpected:
            print(f"[Init] 警告：出现 {len(unexpected)} 个冗余权重，例如 {unexpected[:5]}")
        init_epoch = blob.get("epoch", None)
        if init_epoch is not None:
            print(f"[Init] 已加载 checkpoint (epoch={init_epoch}) -> {init_path}")
        else:
            print(f"[Init] 已加载 checkpoint -> {init_path}")

    if any(torch.is_complex(p) for p in model.parameters()):
        if not args.no_amp:
            print("[AMP] Detected complex-valued parameters; disabling AMP for stability.")
        args.no_amp = True

    # -------------------------------------------------
    # 1. 全局实例化物理损失模块（放在优化器之前）
    # -------------------------------------------------
    physics_criterion = PhysicsLoss(
        dx=args.pde_dx,
        dy=args.pde_dy,
        dt=args.pde_dt,
        D=args.pde_diffusivity,
    ).to(device)
    print(
        f"[Physics] dx={args.pde_dx:.6f}, dy={args.pde_dy:.6f}, "
        f"dt={args.pde_dt:.6f}, D={args.pde_diffusivity:.6f}, "
        f"target_weight={args.pde_weight}"
    )

    use_prior = args.algo in {"mambano", "mambano_no_lno"} and not args.no_diffusion_prior and args.diff_weight > 0
    diffusion_unet = noise_scheduler = None
    if use_prior:
        diffusion_unet, noise_scheduler = load_prior(
            args.diffusion_checkpoint, train_loader.dataset, args.grid_size, args.seq_len, device
        )
    protocol = {
        "source_target": "mask_centroid" if args.supervise_src else "disabled",
        "source_weight": args.src_loss_weight, "source_sigma": args.src_gauss_sigma,
        "pde_weight": args.pde_weight, "diff_weight": args.diff_weight if use_prior else 0.0,
        "dx": args.pde_dx, "dy": args.pde_dy, "dt": args.pde_dt, "D": args.pde_diffusivity,
        "seq_len": args.seq_len, "stride": args.stride, "c_activation": args.c_activation,
        "pde_warmup": args.pde_warmup, "diff_start_epoch": args.diff_start_epoch,
        "diff_warmup_epochs": args.diff_warmup_epochs, "train_records": len(train_loader.dataset.sample_ids),
    }
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if args.scheduler == "cosine":
        def lr_lambda(epoch):
            if epoch < args.warmup_epochs and args.warmup_epochs > 0:
                return float(epoch + 1) / float(args.warmup_epochs)
            progress = (epoch - args.warmup_epochs) / max(1, (args.epochs - args.warmup_epochs))
            return 0.5 * (1.0 + np.cos(np.pi * progress))
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)
    else:
        sch = torch.optim.lr_scheduler.StepLR(opt, step_size=args.scheduler_step, gamma=args.scheduler_gamma)

    loss_fn = nn.L1Loss()
    amp = AmpHelper(enabled=not args.no_amp)

    # Checkpoints
    ckpt_dir = Path(args.checkpoint_dir); ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_best = ckpt_dir / f"best_{run_name}.pth"
    ckpt_latest = ckpt_dir / f"latest_{run_name}.pth"
    metric_paths = {
        "rmse": ckpt_dir / f"best_rmse_{run_name}.pth",
        "mae": ckpt_dir / f"best_mae_{run_name}.pth",
        "grad_rmse": ckpt_dir / f"best_grad_rmse_{run_name}.pth",
        "ssim": ckpt_dir / f"best_ssim_{run_name}.pth",
    }
    ckpt_beats_reference = ckpt_dir / f"best_beats_reference_{run_name}.pth"

    # CSV log (包含所有物理和图像指标)
    csv_path = (
        Path(log_dir) / f"log_resume_{int(time.time())}.csv"
        if args.resume
        else Path(log_dir) / "log.csv"
    )
    print(f"[Log] CSV -> {csv_path}")
    with open(csv_path, "w") as f:
        f.write(
            "epoch,train_l1,train_src_bce,train_data_loss,"
            "train_pde_raw,train_pde_weighted,train_diff_raw,train_diff_weighted,train_total_loss,"
            "pde_weight,diff_weight,"
            "val_MSE,val_RMSE,val_GradRMSE,val_SSIM,val_MAE,"
            "val_Active_RMSE,val_Active_MAE,val_Active_Rel_L1,"
            "val_High_RMSE,val_Crop_SSIM,val_R2,"
            "val_QualityScore,val_BeatsReference,"
            "val_src_bce,val_Src_Dist,"
            "epoch_seconds,run_elapsed_seconds,run_eta_seconds\n"
        )

    #：现在我们用 RMSE 来作为保存最佳模型的监控指标（越小越好）
    best_metric = float("inf")
    best_individual = {"rmse": float("inf"), "mae": float("inf"), "grad_rmse": float("inf"), "ssim": float("-inf")}
    best_reference_score = float("inf")
    quality_anchor = None
    no_improve = 0
    show_progress = (not args.no_progress) and (sys.stderr.isatty() or args.force_progress)
    start_epoch = 1

    if args.resume:
        resume_path = Path(args.resume).expanduser()
        if not resume_path.exists():
            raise FileNotFoundError(f"[Resume] 找不到断点文件: {resume_path}")
        print(f"[Resume] {resume_path}")
        checkpoint = torch.load(resume_path, map_location=device)
        check_partition(checkpoint, data_partition)
        if (checkpoint.get("protocol") != protocol or checkpoint.get("arch", arch) != arch
                or checkpoint.get("algo", args.algo) != args.algo):
            raise ValueError("Resume checkpoint uses a different training protocol or architecture")

        # 1. 恢复模型和物理算子权重
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        if "physics_state" in checkpoint:
            physics_criterion.load_state_dict(checkpoint["physics_state"])

        # 2. 恢复 Epoch 和最佳指标
        start_epoch = checkpoint.get("epoch", 0) + 1
        best_metric = checkpoint.get("best_val_metric", checkpoint.get("best_val_rmse", float("inf")))
        saved_best_individual = checkpoint.get("best_individual")
        if isinstance(saved_best_individual, dict):
            for metric_name in best_individual:
                if metric_name in saved_best_individual:
                    best_individual[metric_name] = float(saved_best_individual[metric_name])
        best_reference_score = float(checkpoint.get("best_reference_score", best_reference_score))
        saved_quality_anchor = checkpoint.get("quality_anchor")
        if isinstance(saved_quality_anchor, (list, tuple)) and len(saved_quality_anchor) == 5:
            quality_anchor = tuple(float(value) for value in saved_quality_anchor)
        no_improve = int(checkpoint.get("no_improve", 0))

        # 3. 恢复优化器和调度器
        if "optimizer_state_dict" in checkpoint:
            opt.load_state_dict(checkpoint["optimizer_state_dict"])
            if "scheduler_state_dict" in checkpoint:
                sch.load_state_dict(checkpoint["scheduler_state_dict"])
            print("[Resume] 成功恢复 Optimizer 和 Scheduler 状态。")
        else:
            print("[警告] 该 Checkpoint 中没有优化器状态！AdamW 将重新初始化。")
            # 仅保留模型参数的断点需要恢复学习率进度。
            print(f"[Resume] 正在将学习率调度器快进到 Epoch {start_epoch}...")
            for _ in range(start_epoch - 1):
                sch.step()
        print(f"[Resume] Epoch {start_epoch}, best validation {args.best_metric}: {best_metric:.4f}")

    training_started_at = time.time()
    try:
        for epoch in range(start_epoch, args.epochs + 1):
            epoch_started_at = time.time()

            # ==================================================
            # 动态退火预热 (Dynamic Annealing Warm-up)
            # 计算当前的物理损失权重：前 pde_warmup 个 epoch 线性升温到 args.pde_weight，之后保持不变
            # ==================================================
            if args.pde_warmup <= 0:
                current_pde_weight = args.pde_weight
            else:
                current_pde_weight = args.pde_weight * min(1.0, float(epoch) / float(args.pde_warmup))

            if not use_prior:
                current_diff_weight = 0.0
            else:
                diffusion_start_epoch = args.diff_start_epoch
                diff_warmup_epochs = max(1, args.diff_warmup_epochs)
                target_diff_weight = args.diff_weight
                if epoch < diffusion_start_epoch:
                    current_diff_weight = 0.0
                else:
                    diff_progress = (epoch - diffusion_start_epoch) / diff_warmup_epochs
                    current_diff_weight = target_diff_weight * min(1.0, diff_progress)
            train_stats = train_one_epoch(model, train_loader, opt, loss_fn, device, amp,
                                 show_progress=show_progress, epoch=epoch, epochs=args.epochs,
                                 supervise_src=args.supervise_src, src_loss_w=args.src_loss_weight,
                                 need_obs_dim=args.obs_val_dim, src_gauss_sigma=args.src_gauss_sigma,
                                 max_grad_norm=args.grad_clip if args.grad_clip > 0 else None,
                                 physics_criterion=physics_criterion,
                                 pde_weight=current_pde_weight,
                                 diffusion_unet=diffusion_unet,
                                 noise_scheduler=noise_scheduler,
                                 diff_weight=current_diff_weight,
                                 c_activation=args.c_activation,
                                 tv_weight=args.tv_weight,
                                 detail_grad_weight=args.detail_grad_weight,
                                 active_grad_weight=args.active_grad_weight,
                                 laplacian_weight=args.laplacian_weight,
                                 high_conc_weight=args.high_conc_weight,
                                 loss_all_weight=args.loss_all_weight,
                                 loss_active_weight=args.loss_active_weight,
                                 loss_high_weight=args.loss_high_weight,
                                 obs_consistency_weight=args.obs_consistency_weight,
                                 edge_weight=args.edge_weight,
                                 range_weight=args.range_weight,
                                 active_threshold=args.active_threshold,
                                 high_threshold=args.high_threshold,
                                 grad_accum_steps=args.grad_accum_steps)
            tr = train_stats["main"]
            tr_src = train_stats["src"]
            # ---------------------------------------------------------
            # 1. 验证集评估 (接收全新的 5 个浓度指标)
            # ---------------------------------------------------------
            mse_c, rmse_c, g_rmse_c, ssim_c, mae_c, active_rmse_c, active_mae_c, rel_l1_c, high_rmse_c, crop_ssim_c, r2_c = evaluate(model, val_loader, device, amp, show_progress=show_progress,
                                   split="Val", eval_head="c", need_obs_dim=args.obs_val_dim,
                                   src_gauss_sigma=args.src_gauss_sigma,
                                   c_activation=args.c_activation,
                                   active_threshold=args.active_threshold,
                                   high_threshold=args.high_threshold)

            vl_s, vl_dist = evaluate(model, val_loader, device, amp, show_progress=False,
                                   split="ValSrc", eval_head="src", need_obs_dim=args.obs_val_dim,
                                   src_gauss_sigma=args.src_gauss_sigma,
                                   c_activation=args.c_activation,
                                   active_threshold=args.active_threshold,
                                   high_threshold=args.high_threshold)
            if quality_anchor is None:
                quality_anchor = (rmse_c, mae_c, g_rmse_c, ssim_c, active_rmse_c)
            base_quality = quality_selection_score(
                rmse_c, mae_c, g_rmse_c, ssim_c,
                quality_anchor[0], quality_anchor[1], quality_anchor[2], quality_anchor[3],
            )
            if args.quality_active_weight > 0:
                active_anchor = max(float(quality_anchor[4]), 1e-12)
                active_ratio = float(active_rmse_c) / active_anchor
                quality_score = (base_quality * 4.0 + args.quality_active_weight * active_ratio) / (4.0 + args.quality_active_weight)
            else:
                quality_score = base_quality
            passed_reference = beats_quality_reference(
                rmse_c, mae_c, g_rmse_c, ssim_c,
                args.reference_rmse, args.reference_mae,
                args.reference_grad_rmse, args.reference_ssim,
            )

            sch.step()

            # ---------------------------------------------------------
            # 2. TensorBoard 记录
            # ---------------------------------------------------------
            writer.add_scalar("loss/train_l1", tr, epoch)
            if not math.isnan(tr_src):
                writer.add_scalar("loss/train_src_bce", tr_src, epoch)
            writer.add_scalar("loss/train_data_total", train_stats["data"], epoch)
            writer.add_scalar("loss/train_pde_raw", train_stats["pde_raw"], epoch)
            writer.add_scalar("loss/train_pde_weighted", train_stats["pde_weighted"], epoch)
            writer.add_scalar("loss/train_diff_raw", train_stats["diff_raw"], epoch)
            writer.add_scalar("loss/train_diff_weighted", train_stats["diff_weighted"], epoch)
            writer.add_scalar("loss/train_total", train_stats["total"], epoch)

            writer.add_scalar("metric/val_MSE", mse_c, epoch)
            writer.add_scalar("metric/val_RMSE", rmse_c, epoch)
            writer.add_scalar("metric/val_Grad_RMSE", g_rmse_c, epoch)
            writer.add_scalar("metric/val_SSIM", ssim_c, epoch)

            # 浓度场指标
            writer.add_scalar("metric/val_MAE", mae_c, epoch)
            writer.add_scalar("metric/val_Active_RMSE", active_rmse_c, epoch)
            writer.add_scalar("metric/val_Active_MAE", active_mae_c, epoch)
            writer.add_scalar("metric/val_Active_Rel_L1_percent", rel_l1_c, epoch)
            writer.add_scalar("metric/val_High_RMSE", high_rmse_c, epoch)
            writer.add_scalar("metric/val_Crop_SSIM", crop_ssim_c, epoch)
            writer.add_scalar("metric/val_R2", r2_c, epoch)
            writer.add_scalar("metric/val_QualityScore", quality_score, epoch)
            writer.add_scalar("metric/val_BeatsReference", float(passed_reference), epoch)

            writer.add_scalar("physics/pde_weight", current_pde_weight, epoch)
            writer.add_scalar("physics/diff_weight", current_diff_weight, epoch)

            if not np.isnan(vl_s):
                writer.add_scalar("loss/val_src_bce", vl_s, epoch)
                writer.add_scalar("metric/val_source_pixel_error", vl_dist, epoch)

            # ---------------------------------------------------------
            # 3. CSV 记录 ( 严格按照新表头顺序写入)
            # ---------------------------------------------------------
            epoch_seconds = time.time() - epoch_started_at
            run_elapsed_seconds = time.time() - training_started_at
            completed_this_run = epoch - start_epoch + 1
            mean_epoch_seconds = run_elapsed_seconds / max(completed_this_run, 1)
            run_eta_seconds = mean_epoch_seconds * max(args.epochs - epoch, 0)

            with open(csv_path, "a") as f:
                f.write(f"{epoch},{tr:.6f},{tr_src if not math.isnan(tr_src) else float('nan'):.6f},"
                        f"{train_stats['data']:.6f},{train_stats['pde_raw']:.6f},{train_stats['pde_weighted']:.6f},"
                        f"{train_stats['diff_raw']:.6f},{train_stats['diff_weighted']:.6f},{train_stats['total']:.6f},"
                        f"{current_pde_weight:.8f},{current_diff_weight:.8f},"
                        f"{mse_c:.6f},{rmse_c:.6f},{g_rmse_c:.6f},{ssim_c:.6f},{mae_c:.6f},"
                        f"{active_rmse_c:.6f},{active_mae_c:.6f},{rel_l1_c:.6f},"
                        f"{high_rmse_c:.6f},{crop_ssim_c:.6f},{r2_c:.6f},"
                        f"{quality_score:.6f},{int(passed_reference)},"
                        f"{vl_s:.6f},{vl_dist:.6f},"
                        f"{epoch_seconds:.3f},{run_elapsed_seconds:.3f},{run_eta_seconds:.3f}\n")

            # ---------------------------------------------------------
            # 4. 早停机制 (Early Stopping)
            # ---------------------------------------------------------
            monitor_metric = {
                "quality": quality_score,
                "rmse": rmse_c,
                "active_rmse": active_rmse_c,
                "high_rmse": high_rmse_c,
            }[args.best_metric]
            improved = (best_metric - monitor_metric) > args.early_stop_min_delta
            if improved:
                best_metric = monitor_metric
                no_improve = 0
                torch.save({"epoch": epoch, "data_partition": data_partition, "protocol": protocol,
                            "state_dict": model.state_dict(),
                            "optimizer_state_dict": opt.state_dict(),
                            "scheduler_state_dict": sch.state_dict(),
                            "physics_state": physics_criterion.state_dict(),
                            "best_val_metric": best_metric, "best_metric_name": args.best_metric,
                            "best_val_mse": mse_c,
                            "best_val_rmse": rmse_c, "best_val_active_rmse": active_rmse_c,
                            "best_val_high_rmse": high_rmse_c, "best_val_mae": mae_c,
                            "best_val_grad_rmse": g_rmse_c, "best_val_ssim": ssim_c,
                            "best_val_quality_score": quality_score,
                            "beats_reference": passed_reference, "arch": arch,
                            "algo": args.algo, "grid_size": args.grid_size}, ckpt_best)
            else:
                if epoch >= args.early_stop_start_epoch:
                    no_improve += 1

            individual_values = {
                "rmse": rmse_c,
                "mae": mae_c,
                "grad_rmse": g_rmse_c,
                "ssim": ssim_c,
            }
            for metric_name, metric_value in individual_values.items():
                is_better = (
                    metric_value > best_individual[metric_name]
                    if metric_name == "ssim"
                    else metric_value < best_individual[metric_name]
                )
                if is_better:
                    best_individual[metric_name] = metric_value
                    torch.save({"epoch": epoch, "data_partition": data_partition, "protocol": protocol,
                                "state_dict": model.state_dict(),
                                "optimizer_state_dict": opt.state_dict(),
                                "scheduler_state_dict": sch.state_dict(),
                                "physics_state": physics_criterion.state_dict(),
                                "best_val_metric": metric_value, "best_metric_name": metric_name,
                                "best_val_mse": mse_c,
                                "best_val_rmse": rmse_c, "best_val_active_rmse": active_rmse_c,
                                "best_val_high_rmse": high_rmse_c, "best_val_mae": mae_c,
                                "best_val_grad_rmse": g_rmse_c, "best_val_ssim": ssim_c,
                                "best_val_quality_score": quality_score,
                                "beats_reference": passed_reference, "arch": arch,
                                "algo": args.algo, "grid_size": args.grid_size}, metric_paths[metric_name])

            if passed_reference and quality_score < best_reference_score:
                best_reference_score = quality_score
                torch.save({"epoch": epoch, "data_partition": data_partition, "protocol": protocol,
                            "state_dict": model.state_dict(),
                            "optimizer_state_dict": opt.state_dict(),
                            "scheduler_state_dict": sch.state_dict(),
                            "physics_state": physics_criterion.state_dict(),
                            "best_val_metric": quality_score, "best_metric_name": "beats_reference",
                            "best_val_mse": mse_c,
                            "best_val_rmse": rmse_c, "best_val_active_rmse": active_rmse_c,
                            "best_val_high_rmse": high_rmse_c, "best_val_mae": mae_c,
                            "best_val_grad_rmse": g_rmse_c, "best_val_ssim": ssim_c,
                            "best_val_quality_score": quality_score,
                            "beats_reference": True, "arch": arch,
                            "algo": args.algo, "grid_size": args.grid_size}, ckpt_beats_reference)

            # 每轮保存完整训练状态，服务器中断后可精确从最近一轮恢复。
            torch.save({"epoch": epoch, "data_partition": data_partition, "protocol": protocol,
                        "state_dict": model.state_dict(),
                        "optimizer_state_dict": opt.state_dict(),
                        "scheduler_state_dict": sch.state_dict(),
                        "physics_state": physics_criterion.state_dict(),
                        "best_val_metric": best_metric, "best_metric_name": args.best_metric,
                        "best_val_mse": mse_c,
                        "best_val_rmse": rmse_c, "best_val_active_rmse": active_rmse_c,
                        "best_val_high_rmse": high_rmse_c, "best_val_mae": mae_c,
                        "best_val_grad_rmse": g_rmse_c, "best_val_ssim": ssim_c,
                        "best_val_quality_score": quality_score,
                        "beats_reference": passed_reference,
                        "best_individual": best_individual,
                        "best_reference_score": best_reference_score,
                        "quality_anchor": quality_anchor,
                        "no_improve": no_improve,
                        "arch": arch, "algo": args.algo,
                        "grid_size": args.grid_size}, ckpt_latest)

            # ---------------------------------------------------------
            # 5. 控制台打印
            # ---------------------------------------------------------
            print(f"[{epoch:03d}/{args.epochs}] train(L1)={tr:.4f} | "
                  f"parts(data/pde/diff)={train_stats['data']:.4f}/{train_stats['pde_weighted']:.4g}/{train_stats['diff_weighted']:.4g} | "
                  f"RMSE={rmse_c:.4f} ActiveRMSE={active_rmse_c:.4f} HighRMSE={high_rmse_c:.4f} "
                  f"SSIM={ssim_c:.3f} CropSSIM={crop_ssim_c:.3f} R2={r2_c:.4f} "
                  f"Quality={quality_score:.4f} PassBase={int(passed_reference)} "
                  f"| val(src) BCE={vl_s:.4f} Dist={vl_dist:.2f}px "
                  f"(best {args.best_metric} {best_metric:.4f}) "
                  f"| time(epoch/elapsed/eta)={format_duration(epoch_seconds)}/"
                  f"{format_duration(run_elapsed_seconds)}/{format_duration(run_eta_seconds)}")

            if epoch >= args.early_stop_start_epoch and args.early_stop_patience > 0 and no_improve >= args.early_stop_patience:
                print(
                    f"[EarlyStop] patience reached at epoch {epoch}. "
                    f"Best {args.best_metric}={best_metric:.4f}"
                )
                break

        if args.skip_final_test:
            print("\n[Calibration] 跳过测试集评估；本次结果仅用于验证集选参。")
            return

        # =========================================================
        # 最优测试阶段 (FINAL TEST RESULT)
        # =========================================================
        if not ckpt_best.is_file():
            raise FileNotFoundError(f"No validation-selected checkpoint: {ckpt_best}")
        state = torch.load(ckpt_best, map_location=device)
        check_partition(state, data_partition)
        if state.get("protocol") != protocol or state.get("arch") != arch:
            raise ValueError("The selected checkpoint does not match the training configuration")
        model.load_state_dict(state["state_dict"], strict=True)

        # Keep this tuple aligned with evaluate(..., eval_head="c").
        t_mse, t_rmse, t_g_rmse, t_ssim, t_mae, t_active_rmse, t_active_mae, t_rel_l1, t_high_rmse, t_crop_ssim, t_r2 = evaluate(
            model, test_loader, device, amp, show_progress=False, split="TestC",
            eval_head="c", need_obs_dim=args.obs_val_dim,
            src_gauss_sigma=args.src_gauss_sigma, c_activation=args.c_activation,
            active_threshold=args.active_threshold, high_threshold=args.high_threshold,
        )
        t_s_bce, t_s_dist = evaluate(
            model, test_loader, device, amp, show_progress=False, split="TestS",
            eval_head="src", need_obs_dim=args.obs_val_dim,
            src_gauss_sigma=args.src_gauss_sigma, c_activation=args.c_activation,
            active_threshold=args.active_threshold, high_threshold=args.high_threshold,
        )

        print(f"\n[FINAL TEST RESULT] RMSE = {t_rmse:.4f} | Grad-RMSE = {t_g_rmse:.4f} | "
              f"SSIM = {t_ssim:.3f} | CropSSIM = {t_crop_ssim:.3f} | MAE = {t_mae:.4f} | "
              f"ActiveRMSE = {t_active_rmse:.4f} | ActiveMAE = {t_active_mae:.4f} | "
              f"Active-Rel-L1 = {t_rel_l1:.2f}% | HighRMSE = {t_high_rmse:.4f} | R2 = {t_r2:.4f} | "
              f"Source_BCE = {t_s_bce:.4f} | Source_Dist = {t_s_dist:.2f}px")
    finally:
        writer.flush(); writer.close()

if __name__ == "__main__":
    main()
