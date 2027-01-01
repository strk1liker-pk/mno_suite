import math
from functools import partial
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from einops import repeat
from timm.layers import DropPath, trunc_normal_
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

from CNOModule import LiftProjectBlock, ResidualBlock, filtered_activation
from training.filtered_networks import LReLu

from models.lno_fusion import WindAwareGCN



class ConvGRU2d(nn.Module):
    """
    专为时空流体演化设计的 2D 卷积 GRU 记忆模块
    将放置在 Mamba U-Net 的最深处（瓶颈层），负责跨帧传递浓度和动量的物理记忆。
    """
    def __init__(self, in_channels, hidden_channels, kernel_size=3):
        super().__init__()
        padding = kernel_size // 2
        self.reset_gate = nn.Conv2d(in_channels + hidden_channels, hidden_channels, kernel_size, padding=padding)
        self.update_gate = nn.Conv2d(in_channels + hidden_channels, hidden_channels, kernel_size, padding=padding)
        self.out_gate = nn.Conv2d(in_channels + hidden_channels, hidden_channels, kernel_size, padding=padding)

    def forward(self, x, h=None):
        if h is None:
            h = torch.zeros(x.size(0), self.out_gate.out_channels, x.size(2), x.size(3), device=x.device, dtype=x.dtype)
        stacked = torch.cat([x, h], dim=1)
        r = torch.sigmoid(self.reset_gate(stacked))
        z = torch.sigmoid(self.update_gate(stacked))
        stacked_r = torch.cat([x, r * h], dim=1)
        h_new = F.tanh(self.out_gate(stacked_r))
        h = (1 - z) * h + z * h_new
        return h

def flops_selective_scan_ref(B=1, L=256, D=768, N=16, with_D=True, with_Z=False, with_Group=True, with_complex=False):
    """
    u: r(B D L)
    delta: r(B D L)
    A: r(D N)
    B: r(B N L)
    C: r(B N L)
    D: r(D)
    z: r(B D L)
    delta_bias: r(D), fp32

    ignores:
        [.float(), +, .softplus, .shape, new_zeros, repeat, stack, to(dtype), silu]
    """
    import numpy as np

    # fvcore.nn.jit_handles
    def get_flops_einsum(input_shapes, equation):
        np_arrs = [np.zeros(s) for s in input_shapes]
        optim = np.einsum_path(equation, *np_arrs, optimize="optimal")[1]
        for line in optim.split("\n"):
            if "optimized flop" in line.lower():
                # divided by 2 because we count MAC (multiply-add counted as one flop)
                flop = float(np.floor(float(line.split(":")[-1]) / 2))
                return flop


    assert not with_complex

    flops = 0 # below code flops = 0
    if False:
        ...
        """
        dtype_in = u.dtype
        u = u.float()
        delta = delta.float()
        if delta_bias is not None:
            delta = delta + delta_bias[..., None].float()
        if delta_softplus:
            delta = F.softplus(delta)
        batch, dim, dstate = u.shape[0], A.shape[0], A.shape[1]
        is_variable_B = B.dim() >= 3
        is_variable_C = C.dim() >= 3
        if A.is_complex():
            if is_variable_B:
                B = torch.view_as_complex(rearrange(B.float(), "... (L two) -> ... L two", two=2))
            if is_variable_C:
                C = torch.view_as_complex(rearrange(C.float(), "... (L two) -> ... L two", two=2))
        else:
            B = B.float()
            C = C.float()
        x = A.new_zeros((batch, dim, dstate))
        ys = []
        """

    flops += get_flops_einsum([[B, D, L], [D, N]], "bdl,dn->bdln")
    if with_Group:
        flops += get_flops_einsum([[B, D, L], [B, N, L], [B, D, L]], "bdl,bnl,bdl->bdln")
    else:
        flops += get_flops_einsum([[B, D, L], [B, D, N, L], [B, D, L]], "bdl,bdnl,bdl->bdln")
    if False:
        ...
        """
        deltaA = torch.exp(torch.einsum('bdl,dn->bdln', delta, A))
        if not is_variable_B:
            deltaB_u = torch.einsum('bdl,dn,bdl->bdln', delta, B, u)
        else:
            if B.dim() == 3:
                deltaB_u = torch.einsum('bdl,bnl,bdl->bdln', delta, B, u)
            else:
                B = repeat(B, "B G N L -> B (G H) N L", H=dim // B.shape[1])
                deltaB_u = torch.einsum('bdl,bdnl,bdl->bdln', delta, B, u)
        if is_variable_C and C.dim() == 4:
            C = repeat(C, "B G N L -> B (G H) N L", H=dim // C.shape[1])
        last_state = None
        """

    in_for_flops = B * D * N
    if with_Group:
        in_for_flops += get_flops_einsum([[B, D, N], [B, D, N]], "bdn,bdn->bd")
    else:
        in_for_flops += get_flops_einsum([[B, D, N], [B, N]], "bdn,bn->bd")
    flops += L * in_for_flops
    if False:
        ...
        """
        for i in range(u.shape[2]):
            x = deltaA[:, :, i] * x + deltaB_u[:, :, i]
            if not is_variable_C:
                y = torch.einsum('bdn,dn->bd', x, C)
            else:
                if C.dim() == 3:
                    y = torch.einsum('bdn,bn->bd', x, C[:, :, i])
                else:
                    y = torch.einsum('bdn,bdn->bd', x, C[:, :, :, i])
            if i == u.shape[2] - 1:
                last_state = x
            if y.is_complex():
                y = y.real * 2
            ys.append(y)
        y = torch.stack(ys, dim=2) # (batch dim L)
        """

    if with_D:
        flops += B * D * L
    if with_Z:
        flops += B * D * L
    if False:
        ...
        """
        out = y if D is None else y + u * rearrange(D, "d -> d 1")
        if z is not None:
            out = out * F.silu(z)
        out = out.to(dtype=dtype_in)
        """

    return flops


class PatchMerging2D(nn.Module):
    r""" Patch Merging Layer."""

    def __init__(self, dim, out_channels, insize, outsize, norm_layer=nn.LayerNorm):
        super().__init__()
        self.in_channels = dim
        self.out_channels = out_channels
        # self.norm = norm_layer(4 * dim)
        self.in_size = insize
        self.out_size = outsize
        self.conv_kernel = 1
        pad = (self.conv_kernel-1)//2

        self.convolution = torch.nn.Conv2d(in_channels = self.in_channels, out_channels=self.out_channels, kernel_size=self.conv_kernel, padding = pad)

        cutoff_den = 2.0001
        half_width_mult = 0.8
        self.in_cutoff  = self.in_size / cutoff_den # 输入size的截断频率
        self.out_cutoff = self.out_size / cutoff_den
        self.in_halfwidth = half_width_mult*self.in_size - self.in_size / cutoff_den # 0.8 * 采样率 - 截断频率 0.8是为了确定频域范围的半宽度
        self.out_halfwidth = half_width_mult*self.out_size - self.out_size / cutoff_den

        self.act = LReLu(in_channels           = self.in_channels, #In _channels is not used in these settings 这个激活函数只是有输入，是改变不了通道的
                         out_channels          = self.out_channels,
                         in_size               = self.in_size,
                         out_size              = self.out_size,
                         in_sampling_rate      = self.in_size,    # 采样频率
                         out_sampling_rate     = self.out_size,    # 采样频率
                         in_cutoff             = self.in_cutoff,  # 截断频率
                         out_cutoff            = self.out_cutoff,  # 截断频率
                         in_half_width         = self.in_halfwidth,  # 半过渡带宽 f_h
                         out_half_width        = self.out_halfwidth,  # 半过渡带宽 f_h
                         filter_size           = 6,
                         lrelu_upsampling      = 2,
                         is_critically_sampled = False,
                         use_radial_filters    = False)

    def forward(self, x):
        x = self.convolution(x)
        x = x.float()
        # with torch.amp.autocast(enabled=False):
        x = x.contiguous(memory_format = torch.contiguous_format)
        x = x.to(memory_format=torch.channels_last)
        x = filtered_activation(self.act, x.float())
        # x = self.norm(x)

        return x

class SS2D(nn.Module):
    def __init__(
        self,
        d_model,
        d_state=16,
        # d_state="auto", # 20240109
        insize = 64,
        use_scan: bool = True,
        d_conv=3,
        expand=2,
        dt_rank="auto",
        dt_min=0.001,
        dt_max=0.1,
        dt_init="random",
        dt_scale=1.0,
        dt_init_floor=1e-4,
        dropout=0.,
        conv_bias=True,
        bias=False,
        device=None,
        dtype=None,
        **kwargs,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.use_scan = bool(use_scan)
        # self.d_state = math.ceil(self.d_model / 6) if d_state == "auto" else d_model # 20240109
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        self.conv2d = nn.Conv2d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            groups=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,
            **factory_kwargs,
        )
        # self.act = nn.SiLU()
        self.in_size = insize
        cutoff_den = 2.0001
        half_width_mult = 0.8
        self.in_cutoff  = self.in_size / cutoff_den # 输入size的截断频率
        self.in_halfwidth = half_width_mult*self.in_size - self.in_size / cutoff_den # 0.8 * 采样率 - 截断频率 0.8是为了确定频域范围的半宽度
        self.act = LReLu(in_channels           = self.d_inner, #In _channels is not used in these settings
                         out_channels          = self.d_inner,
                         in_size               = self.in_size,
                         out_size              = self.in_size,
                         in_sampling_rate      = self.in_size,    # 采样频率
                         out_sampling_rate     = self.in_size,    # 采样频率
                         in_cutoff             = self.in_cutoff,  # 截断频率
                         out_cutoff            = self.in_cutoff,  # 截断频率
                         in_half_width         = self.in_halfwidth,  # 半过渡带宽 f_h
                         out_half_width        = self.in_halfwidth,  # 半过渡带宽 f_h
                         filter_size           = 6,
                         lrelu_upsampling      = 2,
                         is_critically_sampled = False,
                         use_radial_filters    = False)

        self.x_proj = (
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
        )
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0)) # (K=4, N, inner)
        del self.x_proj

        self.dt_projs = (
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
        )
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in self.dt_projs], dim=0)) # (K=4, inner, rank)
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0)) # (K=4, inner)
        del self.dt_projs

        self.A_logs = self.A_log_init(self.d_state, self.d_inner, copies=4, merge=True) # (K=4, D, N)
        self.Ds = self.D_init(self.d_inner, copies=4, merge=True) # (K=4, D, N)

        self.forward_core = self.forward_corev1

        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else None

    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4, **factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)

        # Initialize special dt projection to preserve variance at initialization
        dt_init_std = dt_rank**-0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        # Initialize dt bias so that F.softplus(dt_bias) is between dt_min and dt_max
        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        # Our initialization would set all Linear.bias to zero, need to mark this one as _no_reinit
        dt_proj.bias._no_reinit = True

        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=1, device=None, merge=True):
        # S4D real initialization
        A = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=d_inner,
        ).contiguous()
        A_log = torch.log(A)  # Keep A_log in fp32
        if copies > 1:
            A_log = repeat(A_log, "d n -> r d n", r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=1, device=None, merge=True):
        # D "skip" parameter
        D = torch.ones(d_inner, device=device)
        if copies > 1:
            D = repeat(D, "n1 -> r n1", r=copies)
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)  # Keep in fp32
        D._no_weight_decay = True
        return D

    def forward_corev0(self, x: torch.Tensor):
        self.selective_scan = selective_scan_fn

        B, C, H, W = x.shape
        L = H * W
        K = 4

        # 这里是4个不同方向的扫描，先扫描，再输入SSM
        x_hwwh = torch.stack([x.contiguous().view(B, -1, L), torch.transpose(x, dim0=2, dim1=3).contiguous().view(B, -1, L)], dim=1).view(B, 2, -1, L)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1) # (b, k, d, l)

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
        # x_dbl = x_dbl + self.x_proj_bias.view(1, K, -1, 1)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)
        # dts = dts + self.dt_projs_bias.view(1, K, -1, 1)

        xs = xs.float().view(B, -1, L) # (b, k * d, l) [16, 128, 4096]
        dts = dts.contiguous().float().view(B, -1, L) # (b, k * d, l) [16, 128, 4096]
        Bs = Bs.float().view(B, K, -1, L) # (b, k, d_state, l) [16, 4, 16, 4096]
        Cs = Cs.float().view(B, K, -1, L) # (b, k, d_state, l) [16, 4, 16, 4096]
        Ds = self.Ds.float().view(-1) # (k * d)
        # As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)  # (k * d, d_state) [128, 16]
        A_safe = torch.clamp(self.A_logs.float(), min=1e-6, max=math.log(1e+3))
        As = -torch.exp(A_safe)
        dt_projs_bias = self.dt_projs_bias.float().view(-1) # (k * d)
        dts = torch.clamp(dts,min=1e-6,max = 10.0)
        out_y = self.selective_scan(
            xs, dts,
            As, Bs, Cs, Ds, z=None,
            delta_bias=dt_projs_bias,
            delta_softplus=True,
            return_last_state=False,
        ).view(B, K, -1, L)
        assert out_y.dtype == torch.float

        inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(B, 2, -1, L)
        wh_y = torch.transpose(out_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
        invwh_y = torch.transpose(inv_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)

        return out_y[:, 0], inv_y[:, 0], wh_y, invwh_y

    # an alternative to forward_corev1
    def forward_corev1(self, x: torch.Tensor):
        self.selective_scan = selective_scan_fn

        B, C, H, W = x.shape
        L = H * W
        K = 4

        x_hwwh = torch.stack([x.reshape(B, -1, L), torch.transpose(x, dim0=2, dim1=3).contiguous().reshape(B, -1, L)], dim=1).reshape(B, 2, -1, L)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1) # (b, k, d, l)

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
        # x_dbl = x_dbl + self.x_proj_bias.view(1, K, -1, 1)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)
        # dts = dts + self.dt_projs_bias.view(1, K, -1, 1)

        # 我修改不了进入到selective_scan里的代码，所以我决定逆推到缩放Bs,Cs,Ds或者As
        xs = xs.float().view(B, -1, L) # (b, k * d, l)
        dts = dts.contiguous().float().view(B, -1, L) # (b, k * d, l)
        Bs = Bs.float().view(B, K, -1, L) # (b, k, d_state, l)
        Cs = Cs.float().view(B, K, -1, L) # (b, k, d_state, l)
        Ds = self.Ds.float().view(-1) # (k * d)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)  # (k * d, d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1) # (k * d)

        out_y = self.selective_scan(
            xs, dts,
            As, Bs, Cs, Ds,
            delta_bias=dt_projs_bias,
            delta_softplus=True,
        ).view(B, K, -1, L)
        assert out_y.dtype == torch.float

        inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(B, 2, -1, L)
        wh_y = torch.transpose(out_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
        invwh_y = torch.transpose(inv_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)

        return out_y[:, 0], inv_y[:, 0], wh_y, invwh_y

    def forward(self, x: torch.Tensor, **kwargs):
        B, H, W, C = x.shape

        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1) # (b, h, w, d)

        x = x.permute(0, 3, 1, 2).contiguous(memory_format = torch.contiguous_format)
        x = x.float()
        x = filtered_activation(self.act, self.conv2d(x))
        if self.use_scan:
            y1, y2, y3, y4 = self.forward_core(x)
            assert y1.dtype == torch.float32
            y = y1 + y2 + y3 + y4
            y = torch.transpose(y, dim0=1, dim1=2).contiguous().view(B, H, W, -1)
        else:
            y = x.permute(0, 2, 3, 1).contiguous()
        y = self.out_norm(y)

        z = z.permute(0,3,1,2)
        z = nn.functional.interpolate(z, size = 2*self.in_size,mode='bicubic', antialias = True)
        z = F.silu(z)
        z = nn.functional.interpolate(z, size = self.in_size,mode='bicubic', antialias = True)
        z = z.permute(0,2,3,1)

        y = y * z # self.gamma 目标是:对网络层的输出进行缩放
        # y = y * F.silu(z)
        out = self.out_proj(y)
        if self.dropout is not None:
            out = self.dropout(out)
        return out

class VSSBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 0,
        drop_path: float = 0,
        norm_layer: Callable[..., torch.nn.Module] = partial(nn.LayerNorm, eps=1e-6),
        attn_drop_rate: float = 0,
        d_state: int = 16,
        insize: int = 64,
        use_scan: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.ln_1 = norm_layer(hidden_dim)
        self.self_attention = SS2D(d_model=hidden_dim, dropout=attn_drop_rate, d_state=d_state, insize=insize, use_scan=use_scan, **kwargs)
        self.drop_path = DropPath(drop_path)

    def forward(self, input: torch.Tensor):
        x = input + self.drop_path(self.self_attention(self.ln_1(input)))
        return x

class VSSLayer(nn.Module):
    """ A basic Swin Transformer layer for one stage.
    Args:
        dim (int): Number of input channels.
        depth (int): Number of blocks.
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float | tuple[float], optional): Stochastic depth rate. Default: 0.0
        norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
        downsample (nn.Module | None, optional): Downsample layer at the end of the layer. Default: None
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False.
    """

    def __init__(
        self,
        dim,
        depth,
        attn_drop=0.,
        drop_path=0.,
        norm_layer=nn.LayerNorm,
        downsample=None,
        use_checkpoint=False,
        d_state=16,
        insize = 64,
        outsize = 64,
        out_channels = 128,
        use_scan: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.dim = dim
        self.use_checkpoint = use_checkpoint

        self.blocks = nn.ModuleList([
            VSSBlock(
                hidden_dim=dim,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer,
                attn_drop_rate=attn_drop,
                d_state=d_state,
                insize = insize,
                use_scan=use_scan,
            )
            for i in range(depth)])

        if True: # is this really applied? Yes, but been overriden later in VSSM!
            def _init_weights(module: nn.Module):
                for name, p in module.named_parameters():
                    if name in ["out_proj.weight"]:
                        p = p.clone().detach_() # fake init, just to keep the seed ....
                        nn.init.kaiming_uniform_(p, a=math.sqrt(5))
            self.apply(_init_weights)

        if downsample is not None:
            self.downsample = downsample(dim=dim, out_channels=out_channels, insize=insize, outsize=outsize, norm_layer=norm_layer)
        else:
            self.downsample = None


    def forward(self, x):
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)

        if self.downsample is not None:
            x = x.permute(0,3,1,2)
            x = self.downsample(x)
            x = x.permute(0,2,3,1)
        return x

class VSSLayer_up(nn.Module):
    """ A basic Swin Transformer layer for one stage.
    Args:
        dim (int): Number of input channels.
        depth (int): Number of blocks.
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float | tuple[float], optional): Stochastic depth rate. Default: 0.0
        norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
        downsample (nn.Module | None, optional): Downsample layer at the end of the layer. Default: None
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False.
    """

    def __init__(
        self,
        dim,
        depth,
        attn_drop=0.,
        drop_path=0.,
        norm_layer=nn.LayerNorm,
        upsample=None,
        use_checkpoint=False,
        d_state=16,
        insize = 64,
        beforesize = 64,
        beforechannels = 128,
        use_scan: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.dim = dim
        self.use_checkpoint = use_checkpoint

        self.blocks = nn.ModuleList([
            VSSBlock(
                hidden_dim=dim,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer,
                attn_drop_rate=attn_drop,
                d_state=d_state,
                insize = insize,
                use_scan=use_scan,
            )
            for i in range(depth)])

        if True: # is this really applied? Yes, but been overriden later in VSSM!
            def _init_weights(module: nn.Module):
                for name, p in module.named_parameters():
                    if name in ["out_proj.weight"]:
                        p = p.clone().detach_() # fake init, just to keep the seed ....
                        nn.init.kaiming_uniform_(p, a=math.sqrt(5))
            self.apply(_init_weights)

        if upsample is not None:
            self.upsample = upsample(dim=beforechannels, out_channels=dim, insize=beforesize, outsize=insize, norm_layer=norm_layer)
        else:
            self.upsample = None


    def forward(self, x, skip_x=None):
        # 1. 严格先进行上采样 (比如 16 -> 32)
        if self.upsample is not None:
            x = x.permute(0,3,1,2).contiguous()
            x = self.upsample(x)
            x = x.permute(0,2,3,1).contiguous()

        # 2. 上采样后尺寸完全匹配，再融入对应层级的 Encoder 细节
        if skip_x is not None:
            x = x + skip_x

        # 3. 过 Mamba 扫描模块
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)
        return x

# dims=[8, 16, 32, 64], dims_decoder=[64, 32, 16, 8]
# dims=[16, 32, 64, 128], dims_decoder=[128, 64, 32, 16]
# dims=[32, 64, 128, 256], dims_decoder=[256, 128, 64, 32]
# dims=[48, 96, 192, 384], dims_decoder=[384, 192, 96, 48]

class MambaNO(nn.Module):
    def __init__(self,
                 in_size = 128,
                 embed_dim = 32,
                 obs_val_in_dim = 3,
                 depths=[2, 2, 2, 2],
                 N_res_neck = 6,
                 d_state=16,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm,
                 use_checkpoint=False,
                 use_lno: bool = True,
                 use_scan: bool = True,
                 use_convgru: bool = True,
                 use_gcn: bool = True,
                 backbone_variant: str = "modified",
                 **kwargs):
        super().__init__()

        depths_decoder = depths
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.d_state = d_state
        self.use_scan = use_scan
        self.use_convgru = bool(use_convgru)
        self.use_checkpoint = use_checkpoint
        if backbone_variant not in {"modified", "stable"}:
            raise ValueError(f"Unknown MambaNO backbone_variant: {backbone_variant}")
        self.backbone_variant = backbone_variant
        # 维度与尺寸计算
        if isinstance(embed_dim, int):
            self.dims_encoder = [int(embed_dim * 2 ** i_layer) for i_layer in range(self.num_layers)]
        self.dims_decoder = self.dims_encoder[::-1]

        if isinstance(in_size, int):
            self.encoder_sizes = [int(in_size * 2 ** (-i_layer)) for i_layer in range(self.num_layers)]
        self.decoder_sizes = self.encoder_sizes[::-1]

        # 特征映射层
        self.patch_embed = LiftProjectBlock(in_channels=4, out_channels=self.embed_dim,
                                            in_size=in_size, out_size=in_size, conv_kernel=3)
        self.pos_drop = nn.Dropout(p=drop_rate)
        self.ape = False

        self.downsamples = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        if self.backbone_variant == "modified":
            for i_layer in range(self.num_layers - 1):
                out_c = self.dims_encoder[i_layer + 1]
                self.downsamples.append(nn.Sequential(
                    nn.AvgPool2d(kernel_size=2, stride=2),
                    nn.Conv2d(self.dims_encoder[i_layer], out_c, kernel_size=3, stride=1, padding=1, bias=False),
                    nn.GroupNorm(num_groups=min(out_c, 32), num_channels=out_c)
                ))
                self.upsamples.append(nn.Sequential(
                    nn.Conv2d(self.dims_decoder[i_layer], self.dims_decoder[i_layer + 1],
                              kernel_size=3, stride=1, padding=1, bias=False),
                    norm_layer(self.dims_decoder[i_layer + 1])
                ))

        # ==========================================================
        # 1. Encoder: CNO残差块网络 (局部的下采样骨架)
        # ==========================================================
        self.res_nets = nn.ModuleList() # 外层是一个 ModuleList
        self.N_res = depths
        self.N_res_neck = N_res_neck

        for l in range(self.num_layers):
            blocks = nn.ModuleList() # 内层也是一个 ModuleList
            # 动态判断当前层有几个卷积块：如果到了最深处(瓶颈层)，用 N_res_neck，否则用 depths
            num_blocks = self.N_res_neck if l == self.num_layers - 1 else self.N_res[l]

            for i in range(num_blocks):
                blocks.append(ResidualBlock(channels=self.dims_encoder[l], size=self.encoder_sizes[l],
                                            cutoff_den=2.0001, conv_kernel=3, filter_size=6,
                                            lrelu_upsampling=2, half_width_mult=0.8, radial=False,
                                            batch_norm=True, activation='cno_lrelu'))
            # 把当前层的 blocks 整体作为一个组，塞进外层列表
            self.res_nets.append(blocks)

        # ==========================================================
        # 2. Decoder: CNO残差块网络 (局部的上采样+特征搅拌骨架)
        # ==========================================================
        self.dec_res_nets = nn.ModuleList()
        if self.backbone_variant == "modified":
            for l in range(self.num_layers):
                blocks = nn.ModuleList()
                for i in range(depths_decoder[l]):
                    blocks.append(ResidualBlock(channels=self.dims_decoder[l], size=self.decoder_sizes[l],
                                                cutoff_den=2.0001, conv_kernel=3, filter_size=6,
                                                lrelu_upsampling=2, half_width_mult=0.8, radial=False,
                                                batch_norm=True, activation='cno_lrelu'))
                self.dec_res_nets.append(blocks)

        self.stable_layers = nn.ModuleList()
        self.stable_layers_up = nn.ModuleList()
        if self.backbone_variant == "stable":
            dpr = [value.item() for value in torch.linspace(0, drop_path_rate, sum(depths))]
            dpr_decoder = [value.item() for value in torch.linspace(0, drop_path_rate, sum(depths_decoder))][::-1]
            for i_layer in range(self.num_layers):
                self.stable_layers.append(
                    VSSLayer(
                        dim=self.dims_encoder[i_layer],
                        depth=depths[i_layer],
                        d_state=d_state,
                        drop=drop_rate,
                        attn_drop=attn_drop_rate,
                        drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                        norm_layer=norm_layer,
                        downsample=PatchMerging2D if i_layer < self.num_layers - 1 else None,
                        use_checkpoint=use_checkpoint,
                        insize=self.encoder_sizes[i_layer],
                        outsize=self.encoder_sizes[i_layer + 1] if i_layer < self.num_layers - 1 else None,
                        out_channels=self.dims_encoder[i_layer + 1] if i_layer < self.num_layers - 1 else None,
                        use_scan=use_scan,
                    )
                )
                self.stable_layers_up.append(
                    VSSLayer_up(
                        dim=self.dims_decoder[i_layer],
                        depth=depths_decoder[i_layer],
                        d_state=d_state,
                        drop=drop_rate,
                        attn_drop=attn_drop_rate,
                        drop_path=dpr_decoder[sum(depths_decoder[:i_layer]):sum(depths_decoder[:i_layer + 1])],
                        norm_layer=norm_layer,
                        upsample=PatchMerging2D if i_layer != 0 else None,
                        use_checkpoint=use_checkpoint,
                        insize=self.decoder_sizes[i_layer],
                        beforesize=self.decoder_sizes[i_layer - 1] if i_layer != 0 else None,
                        beforechannels=self.dims_decoder[i_layer - 1] if i_layer != 0 else None,
                        use_scan=use_scan,
                    )
                )

        # 头部输出层
        self.final_conv = LiftProjectBlock(in_channels=self.embed_dim, out_channels=1,
                                           in_size=in_size, out_size=in_size, conv_kernel=3)
        self.final_src = nn.Sequential(
            LiftProjectBlock(in_channels=self.embed_dim, out_channels=16,
                             in_size=in_size, out_size=in_size, conv_kernel=3),
            nn.Conv2d(16, 1, kernel_size=1)
        )

        self.apply(self._init_weights)

        # ======== 稀疏同化模块 (LNO + GCN) ========
        self.use_lno = bool(use_lno)
        if self.use_lno:
            Cb = self.dims_encoder[-1]
            self.obs_val_mlp = nn.Sequential(nn.Linear(obs_val_in_dim, 64), nn.SiLU(), nn.Linear(64, Cb))
            self.gcn = WindAwareGCN(in_dim=Cb, out_dim=Cb, sigma=0.1) if self.backbone_variant == "modified" and use_gcn else None
            self.obs_proj = nn.Linear(Cb, Cb)
            self.lno_topk = 256
            self.topk_alpha = 0.05
            self.topk_min = 64
            self.topk_max = 256
            self.beta_raw = nn.Parameter(torch.tensor(3.0))
            self.obs_alpha = nn.Parameter(torch.tensor(0.01))

            Hb = self.encoder_sizes[-1]
            ys = torch.linspace(0, 1, Hb)
            xs = torch.linspace(0, 1, Hb)
            gy, gx = torch.meshgrid(ys, xs, indexing='ij')
            grid = torch.stack([gx, gy], dim=-1).view(1, Hb * Hb, 2)
            self.register_buffer('lno_grid', grid)
        else:
            self.register_buffer('lno_grid', torch.empty(0, 2), persistent=False)

        # ======== 隐空间大脑 (Latent Solver) ========
        Cb = self.dims_encoder[-1]
        self.latent_mamba = (
            (
                SS2D(
                    d_model=Cb,
                    d_state=self.d_state,
                    insize=self.encoder_sizes[-1],
                    use_scan=True,
                )
                if self.use_scan else nn.Identity()
            )
            if self.backbone_variant == "modified" else None
        )
        self.temporal_gru = (
            ConvGRU2d(in_channels=Cb, hidden_channels=Cb)
            if self.use_convgru else None
        )

    def lno_fuse(self, x_nhwc, obs_pos, obs_val, obs_mask, wind_at_sensors=None):
        B, Hb, Wb, Cb = x_nhwc.shape
        device, dtype = x_nhwc.device, x_nhwc.dtype

        grid = self.lno_grid.to(dtype=dtype, device=device).expand(B, -1, -1)
        pos = obs_pos.to(device=device, dtype=dtype)
        val = obs_val.to(device=device, dtype=dtype)
        mask = obs_mask.to(device=device)
        if mask.dtype is not torch.bool: mask = mask > 0.5

        if mask.sum() == 0:
            return x_nhwc

        gg = (grid ** 2).sum(-1, keepdim=True)
        pp = (pos ** 2).sum(-1).unsqueeze(1)
        gp = torch.einsum('bnd,bmd->bnm', grid, pos)
        r2 = (gg + pp - 2 * gp).transpose(1, 2).float()

        beta = torch.clamp(F.softplus(self.beta_raw) * 4.0 + 8.0, 6.0, 32.0).to(r2.device).float()
        logits = -beta * r2
        logits = logits.masked_fill((~mask).unsqueeze(-1), -1e9)

        M = logits.size(1)
        k = min(self.topk_max, max(self.topk_min, int(math.ceil(self.topk_alpha * M))))
        if 0 < k < M:
            vals, idxs = torch.topk(logits, k=k, dim=1)
            new_logits = torch.full_like(logits, -1e9)
            new_logits.scatter_(1, idxs, vals)
            logits = new_logits

        w = torch.softmax(logits, dim=1) # [B, M, HbWb]

        v_emb = self.obs_val_mlp(val.float())
        if self.gcn is not None:
            v_emb = self.gcn(v_emb, pos, wind_at_sensors, mask)

        # 对齐的张量乘法
        agg = torch.einsum('bmh,bmc->bhc', w, v_emb).view(B, Hb, Wb, Cb).to(dtype)
        agg_proj = self.obs_proj(agg)

        return x_nhwc + self.obs_alpha * agg_proj

    def _init_weights(self, m: nn.Module):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_features(self, x):
        skip_list = []
        x = self.patch_embed(x.contiguous()) # (B, C, H, W)
        x = x.permute(0,2,3,1).contiguous()  # (B, H, W, C)
        x = self.pos_drop(x)

        if self.backbone_variant == "stable":
            for i, layer in enumerate(self.stable_layers):
                y_nchw = x.permute(0, 3, 1, 2).contiguous()
                for block in self.res_nets[i]:
                    y_nchw = block(y_nchw)
                y_nhwc = y_nchw.permute(0, 2, 3, 1).contiguous()
                skip_list.append(y_nhwc)
                x = layer(y_nhwc)
            return x, skip_list

        for i in range(self.num_layers):
            # 2. 为 CNO 残差块准备 NCHW 输入
            y_nchw = x.permute(0, 3, 1, 2).contiguous()

            # 执行卷积残差块
            layer_blocks = self.res_nets[i]
            for blk in layer_blocks:
                # 保持你原始的 checkpoint 逻辑
                if self.use_checkpoint:
                    y_nchw = checkpoint.checkpoint(blk, y_nchw, use_reentrant=False)
                else:
                    y_nchw = blk(y_nchw)

            # 3. 转回 NHWC：存入 skip_list 并作为后续输入
            y_nhwc = y_nchw.permute(0, 2, 3, 1).contiguous()
            skip_list.append(y_nhwc)

            if i < self.num_layers - 1:
                # 整体调用下采样 Sequential (AvgPool + Conv + Norm)
                # 因为该模块内部全是卷积/池化，必须喂 NCHW
                x_nchw = self.downsamples[i](y_nchw)
                # 重新回到 NHWC 轨道
                x = x_nchw.permute(0, 2, 3, 1).contiguous()
            else:
                x = y_nhwc

        return x, skip_list

    def forward_features_up(self, x, skip_list):
        if self.backbone_variant == "stable":
            for index, layer_up in enumerate(self.stable_layers_up):
                x = layer_up(x, skip_x=skip_list[-(index + 1)])
            return x

        # x 此时是 (B, H, W, C)
        for inx in range(self.num_layers):
            if inx == 0:
                x = x + skip_list[-1]
            else:
                # 【正确的上采样逻辑】
                x_nchw = x.permute(0,3,1,2).contiguous()
                # 1. 空间分辨率翻倍 (使用最近邻或双线性防棋盘效应)
                x_up = F.interpolate(x_nchw, scale_factor=2.0, mode='bilinear', align_corners=False)
                # 2. 通道维度压缩
                x_up = self.upsamples[inx-1][0](x_up)
                x = x_up.permute(0,2,3,1).contiguous()
                x = self.upsamples[inx-1][1](x) # LayerNorm

                # 3. 加上跳跃连接 (形状一定能对齐)
                x = x + skip_list[-(inx + 1)]

            # 使用 Decoder 残差块搅拌特征
            x_nchw = x.permute(0,3,1,2).contiguous()
            layer_blocks = self.dec_res_nets[inx]
            for blk in layer_blocks:
                if self.use_checkpoint:
                    x_nchw = checkpoint.checkpoint(blk, x_nchw, use_reentrant=False)
                else:
                    x_nchw = blk(x_nchw)
            x = x_nchw.permute(0,2,3,1).contiguous()

        return x

    def forward_final(self, x):
        x = x.permute(0,3,1,2).contiguous()
        pred_c = self.final_conv(x)
        pre_src = self.final_src(x)
        return pred_c, pre_src

    def forward(self, x_seq, obs_pos=None, val_seq=None, obs_mask=None):
        if x_seq.dim() == 4:
            x_seq = x_seq.unsqueeze(1)
            if val_seq is not None: val_seq = val_seq.unsqueeze(1)

        B, T, C_in, H, W = x_seq.shape
        pred_c_list, pred_src_list = [], []

        # 初始化 ConvGRU 的隐藏状态，随着时间 t 不断累积流体惯性
        h_state = None

        #如果已经进行了归一化操作，这里就不需要
        #obs_pos_norm = obs_pos / (self.encoder_sizes[0] - 1.0) if obs_pos is not None else None
        obs_pos_norm = obs_pos if obs_pos is not None else None


        for t in range(T):
            x_t = x_seq[:, t, ...]

            # 1. 编码器降维 (128x128 -> 16x16)
            feat_nhwc, skip_list = self.forward_features(x_t)

            # 2. 隐空间稀疏注入 (GCN + LNO)
            if self.use_lno and (obs_pos_norm is not None) and (val_seq is not None):
                v_t = val_seq[:, t, ...]
                if self.gcn is not None:
                    wind_grid = x_t[:, 2:4, ...]
                    pos_grid = (obs_pos_norm * 2.0 - 1.0).unsqueeze(1)
                    wind_at_sensors = F.grid_sample(wind_grid, pos_grid, align_corners=True)
                    wind_at_sensors = wind_at_sensors.squeeze(2).transpose(1, 2)
                    feat_nhwc = self.lno_fuse(feat_nhwc, obs_pos_norm, v_t, obs_mask, wind_at_sensors)
                else:
                    feat_nhwc = self.lno_fuse(feat_nhwc, obs_pos_norm, v_t, obs_mask)

            if self.backbone_variant == "modified":
                feat_nhwc = self.latent_mamba(feat_nhwc)

            # 4. 隐空间时间动态推演；消融时保持当前帧扫描特征不变。
            if self.temporal_gru is not None:
                feat_nchw = feat_nhwc.permute(0, 3, 1, 2).contiguous()
                h_state = self.temporal_gru(feat_nchw, h_state)
                feat_nhwc = h_state.permute(0, 2, 3, 1).contiguous()

            # 5. 解码器升维与特征重构
            dec_out = self.forward_features_up(feat_nhwc, skip_list)

            # 6. 多头输出预测 (浓度场与源项定位)
            pred_c_t, pred_src_t = self.forward_final(dec_out)

            pred_c_list.append(pred_c_t)
            pred_src_list.append(pred_src_t)

        return {'pred_c': torch.stack(pred_c_list, dim=1), 'pred_src_logit': torch.stack(pred_src_list, dim=1)}

    def print_size(self):
        nparams = sum(param.numel() for param in self.parameters())
        nbytes = sum(param.data.element_size() * param.numel() for param in self.parameters())
        print(f'Total number of model parameters: {nparams} ({nbytes / 2**20:.2f} MiB)')
        return nparams
