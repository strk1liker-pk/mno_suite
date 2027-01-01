import argparse
import csv
import json
import math
import random
import statistics
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


from datasets.real_responses import SENSORS, fit_response_scale, input_digest, normalize_responses, run_parameters


def seed_all(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_rows(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def group_by_experiment(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["experiment_id"], []).append(row)
    for exp_rows in groups.values():
        exp_rows.sort(key=lambda r: to_float(r["time_sec"]))
    return groups


def default_split(experiments, test_ratio=0.2, val_ratio=0.1):
    experiments = sorted(experiments)
    if len(experiments) != len(set(experiments)):
        raise ValueError("Release IDs must be unique before partitioning")
    if not (0 < test_ratio and 0 < val_ratio and test_ratio + val_ratio < 1):
        raise ValueError("Expected positive test and validation fractions with a sum below one")
    n = len(experiments)
    n_test = max(1, round(n * test_ratio))
    n_val = max(1, round(n * val_ratio))
    test = experiments[-n_test:]
    val = experiments[-n_test - n_val:-n_test]
    train = experiments[: -n_test - n_val]
    if not train:
        raise ValueError("训练实验数量为 0，请减少验证/测试比例或手动指定划分。")
    return train, val, test


def normalize_wind(groups, train_experiments):
    values = []
    for exp in train_experiments:
        for row in groups[exp]:
            values.append([to_float(row["wind_dir_1021_vdc"]), to_float(row["wind_speed_1022_vdc"])])
    cols = list(zip(*values))
    stats = []
    for col in cols:
        mean = statistics.fmean(col)
        var = statistics.fmean((v - mean) ** 2 for v in col)
        std = math.sqrt(var) if var > 1e-12 else 1.0
        stats.append((mean, std))
    return stats


def choose_visible_sensors(observed_count, mask_seed):
    if observed_count >= len(SENSORS):
        raise ValueError("observed_count 必须小于传感器总数，至少要留出 1 个传感器。")
    rng = random.Random(mask_seed)
    indices = list(range(len(SENSORS)))
    rng.shuffle(indices)
    visible = sorted(indices[:observed_count])
    hidden = sorted(indices[observed_count:])
    return visible, hidden


class RealSensorWindowDataset(Dataset):
    def __init__(self, groups, experiments, seq_len, stride, observed_count, mask_seed, wind_stats):
        self.groups = groups
        self.experiments = list(experiments)
        self.seq_len = seq_len
        self.stride = stride
        self.visible, self.hidden = choose_visible_sensors(observed_count, mask_seed)
        self.wind_stats = wind_stats
        self.index = []
        for exp in self.experiments:
            n = len(groups[exp])
            if n < seq_len:
                continue
            for start in range(0, n - seq_len + 1, stride):
                self.index.append((exp, start))
        if not self.index:
            raise ValueError("没有可用时间窗口，请减小 --seq-len 或检查输入数据。")

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        exp, start = self.index[idx]
        rows = self.groups[exp][start:start + self.seq_len]
        y = []
        wind = []
        for row in rows:
            y.append([to_float(row[f"gas_{sensor}_norm"]) for sensor in SENSORS])
            wind_raw = [to_float(row["wind_dir_1021_vdc"]), to_float(row["wind_speed_1022_vdc"])]
            wind.append([(v - mean) / std for v, (mean, std) in zip(wind_raw, self.wind_stats)])

        y = torch.tensor(y, dtype=torch.float32)
        wind = torch.tensor(wind, dtype=torch.float32)
        mask = torch.zeros_like(y)
        mask[:, self.visible] = 1.0
        x_sensor = y * mask
        x = torch.cat([x_sensor, mask, wind], dim=-1)
        loss_mask = 1.0 - mask
        return x, y, loss_mask, exp


class SensorTemporalModel(nn.Module):
    def __init__(self, model_type, input_dim=20, output_dim=9, hidden_dim=128, num_layers=2, dropout=0.1):
        super().__init__()
        self.model_type = model_type
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        if model_type == "lstm":
            self.backbone = nn.LSTM(
                hidden_dim, hidden_dim, num_layers=num_layers,
                batch_first=True, dropout=dropout if num_layers > 1 else 0.0,
            )
            self.norm = nn.LayerNorm(hidden_dim)
        elif model_type == "gru":
            self.backbone = nn.GRU(
                hidden_dim, hidden_dim, num_layers=num_layers,
                batch_first=True, dropout=dropout if num_layers > 1 else 0.0,
            )
            self.norm = nn.LayerNorm(hidden_dim)
        elif model_type == "transformer":
            layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim, nhead=4, dim_feedforward=hidden_dim * 4,
                dropout=dropout, batch_first=True, activation="gelu",
            )
            self.backbone = nn.TransformerEncoder(layer, num_layers=num_layers)
            self.norm = nn.LayerNorm(hidden_dim)
        elif model_type == "ours_lite":
            self.backbone = OursLiteBlock(hidden_dim, num_layers=num_layers, dropout=dropout)
            self.norm = nn.LayerNorm(hidden_dim)
        elif model_type == "ours_lite_v2":
            self.backbone = OursLiteV2Block(hidden_dim, num_layers=num_layers, dropout=dropout)
            self.norm = nn.LayerNorm(hidden_dim * 2)
        elif model_type == "resnet":
            self.backbone = TemporalResNetBlock(
                hidden_dim, num_layers=num_layers, dropout=dropout
            )
            self.norm = nn.LayerNorm(hidden_dim)
        elif model_type == "lmo":
            self.backbone = TemporalLMOBlock(
                hidden_dim, num_layers=num_layers, dropout=dropout
            )
            self.norm = nn.LayerNorm(hidden_dim)
        elif model_type == "recfno":
            self.backbone = TemporalRecFNOBlock(
                hidden_dim,
                num_layers=num_layers,
                dropout=dropout,
                modes=16,
            )
            self.norm = nn.LayerNorm(hidden_dim)
        else:
            raise ValueError(f"未知模型类型：{model_type}")
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2 if model_type == "ours_lite_v2" else hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        h = self.input_proj(x)
        if self.model_type in {"lstm", "gru"}:
            h, _ = self.backbone(h)
        else:
            h = self.backbone(h)
        h = self.norm(h)
        return self.head(h)


class OursLiteBlock(nn.Module):
    """真实数据适配版：时序卷积提局部扩散趋势，GRU 建模长时依赖。"""

    def __init__(self, hidden_dim, num_layers, dropout):
        super().__init__()
        self.temporal_blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2, groups=1),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1),
            )
            for _ in range(num_layers)
        ])
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True)
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])

    def forward(self, x):
        h = x
        for block, norm in zip(self.temporal_blocks, self.norms):
            residual = h
            h = block(h.transpose(1, 2)).transpose(1, 2)
            h = norm(h + residual)
        h, _ = self.gru(h)
        return h


class OursLiteV2Block(nn.Module):
    """真实数据适配增强版：多尺度时序卷积 + 双向 GRU，用于离线响应重建。"""

    def __init__(self, hidden_dim, num_layers, dropout):
        super().__init__()
        dilations = [1, 2, 4, 8]
        self.blocks = nn.ModuleList()
        self.norms = nn.ModuleList()
        for i in range(num_layers):
            dilation = dilations[i % len(dilations)]
            padding = 2 * dilation
            self.blocks.append(nn.Sequential(
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=padding, dilation=dilation),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1),
            ))
            self.norms.append(nn.LayerNorm(hidden_dim))
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True, bidirectional=True)

    def forward(self, x):
        h = x
        for block, norm in zip(self.blocks, self.norms):
            residual = h
            h = block(h.transpose(1, 2)).transpose(1, 2)
            h = norm(h + residual)
        h, _ = self.gru(h)
        return h


class TemporalResidualBlock(nn.Module):
    """ResNet 的一维时序适配块。"""

    def __init__(self, hidden_dim, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        residual = x
        h = self.net(x.transpose(1, 2)).transpose(1, 2)
        return self.norm(residual + h)


class TemporalResNetBlock(nn.Module):
    """沿时间轴提取局部响应模式的 ResNet baseline。"""

    def __init__(self, hidden_dim, num_layers, dropout):
        super().__init__()
        self.blocks = nn.ModuleList([
            TemporalResidualBlock(hidden_dim, dropout)
            for _ in range(max(2, num_layers * 2))
        ])

    def forward(self, x):
        h = x
        for block in self.blocks:
            h = block(h)
        return h


class TemporalLMOModuleBlock(nn.Module):
    """LMO 局部算子块的一维时序适配。"""

    def __init__(self, hidden_dim, dropout):
        super().__init__()
        self.local_operator = nn.Sequential(
            nn.Conv1d(
                hidden_dim,
                hidden_dim,
                kernel_size=5,
                padding=2,
                groups=hidden_dim,
                bias=False,
            ),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.operator_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        local = self.local_operator(x.transpose(1, 2)).transpose(1, 2)
        h = self.operator_norm(x + local)
        return self.ffn_norm(h + self.ffn(h))


class TemporalLMOBlock(nn.Module):
    """重复局部算子积分块的 Temporal LMO baseline。"""

    def __init__(self, hidden_dim, num_layers, dropout):
        super().__init__()
        self.blocks = nn.ModuleList([
            TemporalLMOModuleBlock(hidden_dim, dropout)
            for _ in range(max(2, num_layers * 2))
        ])

    def forward(self, x):
        h = x
        for block in self.blocks:
            h = block(h)
        return h


class SpectralConv1d(nn.Module):
    """沿时间轴执行 Fourier operator mapping。"""

    def __init__(self, hidden_dim, modes=16):
        super().__init__()
        self.modes = int(modes)
        scale = 1.0 / max(1, hidden_dim * hidden_dim)
        self.weight = nn.Parameter(
            scale * torch.randn(
                hidden_dim,
                hidden_dim,
                self.modes,
                dtype=torch.cfloat,
            )
        )

    def forward(self, x):
        # x: [B, C, T]
        x_ft = torch.fft.rfft(x.float(), dim=-1)
        mode_count = min(self.modes, x_ft.shape[-1])
        out_ft = torch.zeros(
            x.shape[0],
            x.shape[1],
            x_ft.shape[-1],
            dtype=x_ft.dtype,
            device=x.device,
        )
        out_ft[:, :, :mode_count] = torch.einsum(
            "bim,iom->bom",
            x_ft[:, :, :mode_count],
            self.weight[:, :, :mode_count],
        )
        return torch.fft.irfft(out_ft, n=x.shape[-1], dim=-1)


class TemporalRecFNOBlock(nn.Module):
    """一维 Fourier operator 加 GRU 的 RecFNO 时序适配版。"""

    def __init__(self, hidden_dim, num_layers, dropout, modes=16):
        super().__init__()
        depth = max(2, num_layers * 2)
        self.spectral_layers = nn.ModuleList([
            SpectralConv1d(hidden_dim, modes=modes) for _ in range(depth)
        ])
        self.local_layers = nn.ModuleList([
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1)
            for _ in range(depth)
        ])
        self.norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(depth)
        ])
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)

    def forward(self, x):
        h = x
        for spectral, local, norm in zip(
            self.spectral_layers, self.local_layers, self.norms
        ):
            h_channels = h.transpose(1, 2)
            update = spectral(h_channels) + local(h_channels)
            h = norm(h + self.dropout(torch.nn.functional.gelu(update.transpose(1, 2))))
        h, _ = self.gru(h)
        return h


def masked_l1(pred, target, mask):
    return (torch.abs(pred - target) * mask).sum() / mask.sum().clamp_min(1.0)


def masked_mse(pred, target, mask):
    return (((pred - target) ** 2) * mask).sum() / mask.sum().clamp_min(1.0)


def masked_huber(pred, target, mask, beta=0.05):
    diff = torch.abs(pred - target)
    loss = torch.where(diff < beta, 0.5 * diff * diff / beta, diff - 0.5 * beta)
    return (loss * mask).sum() / mask.sum().clamp_min(1.0)


def masked_delta_l1(pred, target, mask):
    pred_delta = pred[:, 1:] - pred[:, :-1]
    target_delta = target[:, 1:] - target[:, :-1]
    delta_mask = mask[:, 1:] * mask[:, :-1]
    return masked_l1(pred_delta, target_delta, delta_mask)


def reconstruction_loss(pred, target, mask, loss_type, delta_weight):
    if loss_type == "l1":
        value_loss = masked_l1(pred, target, mask)
    elif loss_type == "mse":
        value_loss = masked_mse(pred, target, mask)
    elif loss_type == "huber":
        value_loss = masked_huber(pred, target, mask)
    else:
        raise ValueError(f"未知损失类型：{loss_type}")
    if delta_weight <= 0:
        return value_loss
    return value_loss + delta_weight * masked_delta_l1(pred, target, mask)


def collect_predictions(model, loader, device):
    model.eval()
    preds = []
    trues = []
    masks = []
    with torch.no_grad():
        for x, y, loss_mask, _ in loader:
            x = x.to(device)
            pred = model(x).cpu()
            preds.append(pred)
            trues.append(y)
            masks.append(loss_mask)
    return torch.cat(preds, dim=0), torch.cat(trues, dim=0), torch.cat(masks, dim=0)


def pearson_masked(pred, true, mask):
    values_pred = pred[mask > 0.5].flatten()
    values_true = true[mask > 0.5].flatten()
    if values_pred.numel() < 2:
        return float("nan")
    pred_centered = values_pred - values_pred.mean()
    true_centered = values_true - values_true.mean()
    denom = torch.sqrt((pred_centered ** 2).sum() * (true_centered ** 2).sum()).clamp_min(1e-12)
    return ((pred_centered * true_centered).sum() / denom).item()


def metrics(pred, true, mask):
    diff = (pred - true) * mask
    count = mask.sum().clamp_min(1.0)
    mae = torch.abs(diff).sum() / count
    rmse = torch.sqrt((diff ** 2).sum() / count)
    return {
        "mae": mae.item(),
        "rmse": rmse.item(),
        "pearson": pearson_masked(pred, true, mask),
    }


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"没有内容可写：{path}")
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def train_one(args):
    seed_all(args.seed)
    rows = read_rows(args.input)
    groups = group_by_experiment(rows)
    experiments = sorted(groups)
    train_exps, val_exps, test_exps = default_split(experiments, args.test_ratio, args.val_ratio)
    if args.validation_only:
        groups = {exp: groups[exp] for exp in train_exps + val_exps}
    response_scale = fit_response_scale(row for exp in train_exps for row in groups[exp])
    normalize_responses((row for data in groups.values() for row in data), response_scale)
    wind_stats = normalize_wind(groups, train_exps)

    train_ds = RealSensorWindowDataset(
        groups, train_exps, args.seq_len, args.stride,
        args.observed_count, args.mask_seed, wind_stats,
    )
    val_ds = RealSensorWindowDataset(
        groups, val_exps, args.seq_len, args.eval_stride,
        args.observed_count, args.mask_seed, wind_stats,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = SensorTemporalModel(
        args.model, hidden_dim=args.hidden_dim,
        num_layers=args.num_layers, dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val = float("inf")
    best_state = None
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []
        for x, y, loss_mask, _ in train_loader:
            x = x.to(device)
            y = y.to(device)
            loss_mask = loss_mask.to(device)
            pred = model(x)
            loss = reconstruction_loss(pred, y, loss_mask, args.loss, args.delta_loss_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            train_losses.append(loss.item())

        val_pred, val_true, val_mask = collect_predictions(model, val_loader, device)
        val_metrics = metrics(val_pred, val_true, val_mask)
        train_loss = statistics.fmean(train_losses)
        row = {
            "epoch": epoch,
            "train_l1": train_loss,
            "val_mae": val_metrics["mae"],
            "val_rmse": val_metrics["rmse"],
            "val_pearson": val_metrics["pearson"],
        }
        history.append(row)
        print(
            f"epoch={epoch:03d} train_l1={train_loss:.6f} "
            f"val_rmse={val_metrics['rmse']:.6f} val_mae={val_metrics['mae']:.6f} "
            f"val_pearson={val_metrics['pearson']:.4f}",
            flush=True,
        )
        if val_metrics["rmse"] < best_val:
            best_val = val_metrics["rmse"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = dict(val_metrics)
            best_epoch = epoch

    if best_state is None:
        raise ValueError("No valid validation score")
    validation = {**run_parameters(args), "input_sha256": input_digest(args.input),
                  "best_epoch": best_epoch, "response_scale": response_scale,
                  **{f"val_{k}": v for k, v in best_metrics.items()}}
    if args.validation_only:
        result = dict(validation, model=args.model, observed_count=args.observed_count,
                      seed=args.seed, mask_seed=args.mask_seed, split="validation")
        write_csv(args.outdir / f"validation_{args.model}_obs{args.observed_count}_seed{args.seed}.csv", [result])
        print("VALIDATION", json.dumps(result), flush=True)
        return
    model.load_state_dict(best_state)
    test_ds = RealSensorWindowDataset(
        groups, test_exps, args.seq_len, args.eval_stride,
        args.observed_count, args.mask_seed, wind_stats,
    )
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_pred, test_true, test_mask = collect_predictions(model, test_loader, device)
    test_metrics = metrics(test_pred, test_true, test_mask)

    args.outdir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "args": {key: str(v) if isinstance(v, Path) else v for key, v in vars(args).items()},
        "input_sha256": validation["input_sha256"],
        "sensors": SENSORS,
        "visible_indices": train_ds.visible,
        "hidden_indices": train_ds.hidden,
        "train_experiments": train_exps,
        "val_experiments": val_exps,
        "test_experiments": test_exps,
        "wind_stats": wind_stats,
        "response_scale": response_scale,
        "test_metrics": test_metrics,
    }, args.outdir / f"best_{args.model}_obs{args.observed_count}_seed{args.seed}.pth")

    write_csv(args.outdir / f"history_{args.model}_obs{args.observed_count}_seed{args.seed}.csv", history)
    summary = {
        **validation,
        "model": args.model,
        "observed_count": args.observed_count,
        "mask_seed": args.mask_seed,
        "seed": args.seed,
        "seq_len": args.seq_len,
        "train_windows": len(train_ds),
        "val_windows": len(val_ds),
        "test_windows": len(test_ds),
        "visible_sensors": "|".join(SENSORS[i] for i in train_ds.visible),
        "hidden_sensors": "|".join(SENSORS[i] for i in train_ds.hidden),
        "train_experiments": "|".join(train_exps),
        "val_experiments": "|".join(val_exps),
        "test_experiments": "|".join(test_exps),
        **{f"test_{k}": v for k, v in test_metrics.items()},
    }
    write_csv(args.outdir / f"summary_{args.model}_obs{args.observed_count}_seed{args.seed}.csv", [summary])
    (args.outdir / f"config_{args.model}_obs{args.observed_count}_seed{args.seed}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("TEST", json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--input", type=Path, default=Path("outputs/real_diffusion_wave/diffusion_wave_processed_wide.csv"))
    parser.add_argument("--outdir", type=Path, default=Path("outputs/real_diffusion_wave/train_holdout"))
    parser.add_argument(
        "--model",
        choices=[
            "lstm", "gru", "transformer", "ours_lite", "ours_lite_v2",
            "resnet", "lmo", "recfno",
        ],
        default="ours_lite",
    )
    parser.add_argument("--observed-count", type=int, default=5)
    parser.add_argument("--mask-seed", type=int, default=0)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--eval-stride", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--loss", choices=["l1", "mse", "huber"], default="huber")
    parser.add_argument("--delta-loss-weight", type=float, default=0.2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="")
    args = parser.parse_args()
    train_one(args)


if __name__ == "__main__":
    main()
