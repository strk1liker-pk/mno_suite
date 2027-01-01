import torch
import torch.nn as nn

# =====================================================================
# 1. 纯 ConvLSTM (经典时空预测基准)
# =====================================================================
class ConvLSTMCell(nn.Module):
    def __init__(self, input_dim, hidden_dim, kernel_size=3):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(input_dim + hidden_dim, 4 * hidden_dim, kernel_size, padding=padding)

    def forward(self, x, cur_state):
        h_cur, c_cur = cur_state
        combined = torch.cat([x, h_cur], dim=1)
        gates = self.conv(combined)
        cc_i, cc_f, cc_o, cc_g = torch.split(gates, gates.size(1) // 4, dim=1)
        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)
        c_next = f * c_cur + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next

class ConvLSTM_Baseline(nn.Module):
    def __init__(self, in_ch, out_ch, hidden_dim=64):
        super().__init__()
        self.hidden_dim = hidden_dim
        # 降维特征提取
        self.encoder = nn.Sequential(nn.Conv2d(in_ch, hidden_dim, 3, padding=1), nn.GELU())
        # LSTM 时序推演
        self.lstm_cell = ConvLSTMCell(hidden_dim, hidden_dim)
        # 双头输出 (浓度与源项)
        self.head_c = nn.Conv2d(hidden_dim, out_ch, 1)
        self.head_src = nn.Conv2d(hidden_dim, 1, 1)

    def forward(self, x, *args, **kwargs):
        # 兼容 5D 输入: [B, T, C, H, W]
        B, T, C, H, W = x.shape
        h, c = torch.zeros(B, self.hidden_dim, H, W, device=x.device), torch.zeros(B, self.hidden_dim, H, W, device=x.device)
        out_c, out_src = [], []

        for t in range(T):
            xt = self.encoder(x[:, t])
            h, c = self.lstm_cell(xt, (h, c))
            out_c.append(self.head_c(h))
            out_src.append(self.head_src(h))

        pred_c = torch.stack(out_c, dim=1)      # [B, T, C_out, H, W]
        pred_src = torch.stack(out_src, dim=1)  # [B, T, 1, H, W]
        return {"pred_c": pred_c, "pred_src_logit": pred_src}
