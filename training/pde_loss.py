import math

import torch
import torch.nn.functional as F

def calculate_gas_pde_loss(pred_c, input_batch, dx=1.0, dy=1.0, D_eff=0.1):
    """
    针对 Gas 数据集的物理约束 Loss (Advection-Diffusion Regularization)

    方程形式: (u * dc/dx + v * dc/dy) - D_eff * (d2c/dx2 + d2c/dy2) ≈ 0

    Args:
        pred_c: 模型预测的动态浓度场 [B, 1, H, W]
        input_batch: 列表，input_batch[0] 是输入 x [B, 4, H, W]
        dx, dy: 网格间距，在归一化空间中通常设为 1.0 即可
        D_eff: 有效扩散系数，这里作为平滑权重的超参数
    """
    if not all(math.isfinite(step) and step > 0 for step in (dx, dy)):
        raise ValueError("dx and dy must be finite and positive")
    x_feat = input_batch[0].to(pred_c)
    if x_feat.ndim != 4 or x_feat.shape[1] < 4:
        raise ValueError("Expected mask, sparse concentration, U and V channels")
    u, v = x_feat[:, 2:3], x_feat[:, 3:4]

    # --- 2. 定义卷积核 (Sobel & Laplace) ---
    # Sobel 用于计算更鲁棒的一阶导数
    sobel_x = torch.tensor([[-1, 0, 1],
                            [-2, 0, 2],
                            [-1, 0, 1]], device=pred_c.device, dtype=pred_c.dtype).view(1, 1, 3, 3) / 8.0

    sobel_y = torch.tensor([[-1, -2, -1],
                            [0,  0,  0],
                            [1,  2,  1]], device=pred_c.device, dtype=pred_c.dtype).view(1, 1, 3, 3) / 8.0

    wx, wy = 1 / dx**2, 1 / dy**2
    laplace_k = pred_c.new_tensor([[0, wy, 0], [wx, -2 * (wx + wy), wx], [0, wy, 0]])
    laplace_k = laplace_k.view(1, 1, 3, 3)

    # --- 3. 计算导数 (Padding=1 保持尺寸一致) ---
    # 对流项导数
    dc_dx = F.conv2d(pred_c, sobel_x, padding=1) / dx
    dc_dy = F.conv2d(pred_c, sobel_y, padding=1) / dy

    # 扩散项导数
    laplacian = F.conv2d(pred_c, laplace_k, padding=1)

    # --- 4. 计算物理残差 ---
    # Advection Term (对流): 风把浓度吹向哪里
    advection = u * dc_dx + v * dc_dy

    # Diffusion Term (扩散): 浓度如何自然弥散
    diffusion = D_eff * laplacian

    # Residual = 对流 - 扩散 (理想情况下应为0)
    residual = advection - diffusion

    # --- 5. 返回 Loss ---
    # 使用 L1 Loss (Mean Absolute Error) 比 L2 更鲁棒，
    # 避免边界异常值主导 Loss，导致梯度爆炸
    return torch.mean(torch.abs(residual))
