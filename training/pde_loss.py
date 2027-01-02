import math

import torch
import torch.nn.functional as F

def calculate_gas_pde_loss(pred_c, input_batch, dx=1.0, dy=1.0, D_eff=0.1):
    """
    Steady spatial advection-diffusion regularizer for a single frame.

    Residual: (u * dc/dx + v * dc/dy) - D_eff * (d2c/dx2 + d2c/dy2) ≈ 0

    Args:
        pred_c: predicted concentration [B, 1, H, W]
        input_batch: input_batch[0] contains mask, readings and wind [B, 4, H, W]
        dx, dy: grid spacing
        D_eff: effective diffusivity
    """
    if not all(math.isfinite(step) and step > 0 for step in (dx, dy)):
        raise ValueError("dx and dy must be finite and positive")
    x_feat = input_batch[0].to(pred_c)
    if x_feat.ndim != 4 or x_feat.shape[1] < 4:
        raise ValueError("Expected mask, sparse concentration, U and V channels")
    u, v = x_feat[:, 2:3], x_feat[:, 3:4]

    sobel_x = torch.tensor([[-1, 0, 1],
                            [-2, 0, 2],
                            [-1, 0, 1]], device=pred_c.device, dtype=pred_c.dtype).view(1, 1, 3, 3) / 8.0

    sobel_y = torch.tensor([[-1, -2, -1],
                            [0,  0,  0],
                            [1,  2,  1]], device=pred_c.device, dtype=pred_c.dtype).view(1, 1, 3, 3) / 8.0

    wx, wy = 1 / dx**2, 1 / dy**2
    laplace_k = pred_c.new_tensor([[0, wy, 0], [wx, -2 * (wx + wy), wx], [0, wy, 0]])
    laplace_k = laplace_k.view(1, 1, 3, 3)

    dc_dx = F.conv2d(pred_c, sobel_x, padding=1) / dx
    dc_dy = F.conv2d(pred_c, sobel_y, padding=1) / dy

    laplacian = F.conv2d(pred_c, laplace_k, padding=1)

    advection = u * dc_dx + v * dc_dy

    diffusion = D_eff * laplacian

    residual = advection - diffusion

    return torch.mean(torch.abs(residual))
