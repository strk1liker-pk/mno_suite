import torch
import torch.nn as nn
import torch.nn.functional as F

class WindAwareGCN(nn.Module):
    """
    风向感知图卷积网络 (Wind-Aware GCN)
    用于在稀疏传感器之间构建基于“迎风格式”的有向图，并进行特征传递。
    """
    def __init__(self, in_dim, out_dim, sigma=0.1):
        super().__init__()
        if not 0 < sigma < float("inf"):
            raise ValueError("sigma must be finite and positive")
        self.linear1 = nn.Linear(in_dim, out_dim, bias=False)
        self.linear2 = nn.Linear(out_dim, out_dim, bias=False)
        self.sigma = sigma

    def forward(self, x, pos, wind_vec, mask):
        """
        x: (B, M, C) 传感器的浓度特征
        pos: (B, M, 2) 传感器归一化坐标 [0,1]
        wind_vec: (B, M, 2) 传感器所在位置的风速向量 (u, v)
        mask: (B, M) 有效传感器掩码 (bool)
        """
        B, M, _ = pos.shape

        # 1. 计算距离平方矩阵 (B, M, M)
        dist_sq = torch.cdist(pos, pos) ** 2

        # 行 i 接收列 j 的信息，位移为 p_i - p_j。
        dir_vec = pos.unsqueeze(2) - pos.unsqueeze(1)
        # 增加 eps 防止坐标重合产生 NaN
        dir_vec = F.normalize(dir_vec, p=2, dim=-1, eps=1e-8)

        # 3. 提取风向并计算夹角余弦值
        wind_norm = F.normalize(wind_vec, p=2, dim=-1, eps=1e-8).unsqueeze(2) # (B, M, 1, 2)
        cos_theta = (dir_vec * wind_norm).sum(dim=-1) # (B, M, M)

        # 4. 构建迎风格式边权：距离高斯衰减 * 顺风截断 (max(0, cos))
        # 只保留由上游节点 j 指向目标节点 i 的边。
        weight = torch.exp(- dist_sq / (self.sigma ** 2)) * F.relu(cos_theta)

        # 5. 掩码处理：消除无效/填充节点的影响
        valid_mask = mask.unsqueeze(1) & mask.unsqueeze(2)
        weight = weight.masked_fill(~valid_mask, 0.0)

        weight_sum = weight.sum(dim=-1, keepdim=True)
        # 无上游邻居的行保持为零，避免反向传播经过 0/0。
        weight = weight / weight_sum.masked_fill(weight_sum == 0, 1.0)

        # 图卷积
        out = torch.bmm(weight, x)
        out = F.gelu(self.linear1(out))
        out = self.linear2(out)

        mask_unsq = mask.unsqueeze(-1)
        out = out.masked_fill(~mask_unsq, 0.0)
        x_clean = x.masked_fill(~mask_unsq, 0.0)
        return (out + x_clean).masked_fill(~mask_unsq, 0.0)

def _match_feat_dim(t: torch.Tensor, req: int) -> torch.Tensor:
    if t is None:
        return None
    if t.dim() == 2:  # (B,M) -> (B,M,1)
        t = t.unsqueeze(-1)
    c = t.shape[-1]
    if c == req:
        return t
    if c < req:
        pad = torch.zeros(*t.shape[:-1], req - c, dtype=t.dtype, device=t.device)
        return torch.cat([t, pad], dim=-1)
    return t[..., :req]

class LNOFusion(nn.Module):
    def __init__(self, embed_dim: int, obs_val_in_dim: int = 3, pos_dim: int = 2,
                 hidden: int = 128, mode: str = "attn", grid_size: int | None = None,
                 attn_heads: int = 4, attn_dropout: float = 0.0):
        super().__init__()
        assert mode in ("attn", "scatter")
        self.mode = mode
        self.embed_dim = embed_dim
        self.obs_val_in_dim = obs_val_in_dim
        self.pos_dim = pos_dim
        self.grid_size = grid_size

        self.val_mlp = nn.Sequential(
            nn.Linear(obs_val_in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, embed_dim),
        )
        self.pos_mlp = nn.Sequential(
            nn.Linear(pos_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, embed_dim),
        )
        self.fuse = nn.Sequential(nn.GELU(), nn.Linear(embed_dim, embed_dim))

        self.alpha = nn.Parameter(torch.tensor(0.1))

        if self.mode == "attn":
            self.q_proj = nn.Linear(embed_dim, embed_dim)
            self.k_proj = nn.Linear(embed_dim, embed_dim)
            self.v_proj = nn.Linear(embed_dim, embed_dim)
            self.out_proj = nn.Linear(embed_dim, embed_dim)
            self.h = attn_heads
            self.drop = nn.Dropout(attn_dropout)
        else:
            self.post = nn.Conv2d(embed_dim, embed_dim, kernel_size=1)

        self._proj_c2e = None
        self._proj_e2c = None

    def _ensure_proj(self, C: int, E: int, device):
        if self._proj_c2e is None and C != E:
            self._proj_c2e = nn.Linear(C, E, bias=False).to(device)
            nn.init.normal_(self._proj_c2e.weight, std=0.02)
        if self._proj_e2c is None and C != E:
            self._proj_e2c = nn.Linear(E, C, bias=False).to(device)
            nn.init.normal_(self._proj_e2c.weight, std=0.02)

    def _build_obs_tokens(self, obs_pos, obs_val, obs_mask):
        B, M = obs_pos.shape[:2]
        obs_val = _match_feat_dim(obs_val, self.obs_val_in_dim)
        v = self.val_mlp(obs_val.float())
        p = self.pos_mlp(obs_pos.float())
        tok = self.fuse(v + p)
        if obs_mask is None:
            obs_mask = torch.ones(B, M, dtype=torch.bool, device=tok.device)
        return tok, obs_mask

    def forward(self, x: torch.Tensor, obs_pos, obs_val, obs_mask):
        B, C, H, W = x.shape
        E = self.embed_dim
        obs_tok, mask = self._build_obs_tokens(obs_pos, obs_val, obs_mask)

        if mask.dtype != torch.bool:
            mask = mask.bool()

        if mask.sum() == 0:
            return x

        if self.mode == "attn":
            feat = x.permute(0, 2, 3, 1).reshape(B, H * W, C)
            self._ensure_proj(C, E, x.device)
            if C != E:
                feat = self._proj_c2e(feat)
            Q = self.q_proj(feat)
            K = self.k_proj(obs_tok)
            V = self.v_proj(obs_tok)

            h = max(1, E // 32)
            d = E // h
            Q = Q.view(B, -1, h, d).transpose(1, 2)
            K = K.view(B, -1, h, d).transpose(1, 2)
            V = V.view(B, -1, h, d).transpose(1, 2)

            attn = (Q @ K.transpose(-2, -1)) / (d ** 0.5)
            mask_ = (~mask).unsqueeze(1).unsqueeze(2)
            attn = attn.masked_fill(mask_, float("-inf"))
            attn = attn.softmax(dim=-1)
            attn = self.drop(attn)

            out = attn @ V
            out = out.transpose(1, 2).contiguous().view(B, H * W, E)
            out = self.out_proj(out)
            if C != E:
                out = self._proj_e2c(out)
            out = out.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()
            return x + self.alpha * out

        else:
            assert self.grid_size is not None, "scatter 模式需要指定 grid_size"
            xs = (obs_pos[..., 0].clamp(0, 1) * (W - 1)).round().long()
            ys = (obs_pos[..., 1].clamp(0, 1) * (H - 1)).round().long()
            grid = torch.zeros(B, E, H, W, device=x.device)
            cnt  = torch.zeros(B, 1, H, W, device=x.device)
            tok = obs_tok
            for b in range(B):
                m_idx = mask[b].nonzero(as_tuple=False).squeeze(-1)
                if m_idx.numel() == 0: continue
                xb, yb = xs[b, m_idx], ys[b, m_idx]
                vb = tok[b, m_idx]
                grid[b, :, yb, xb] += vb.t()
                cnt[b, :, yb, xb]  += 1.0
            cnt = cnt.clamp_min_(1.0)
            grid = grid / cnt
            grid = self.post(grid)
            if E != x.size(1):
                proj = nn.Conv2d(E, x.size(1), kernel_size=1, bias=False).to(x.device)
                grid = proj(grid)
            return x + self.alpha * grid
