from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import hashlib
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from datasets.real_responses import fit_response_scale, normalize_responses
from experiments.real_sensors.train_real_sensor_holdout import (
    SENSORS,
    choose_visible_sensors,
    default_split,
    group_by_experiment,
    masked_delta_l1,
    masked_huber,
    masked_l1,
    masked_mse,
    metrics,
    read_rows,
    to_float,
)


# 从“说明.docx”布置示意图读取并规则化得到。坐标原点位于左下角。
# 顺序严格对应 SENSORS = 1001,1002,1003,1004,1005,1023,1024,1025,1006。
IDEALIZED_SENSOR_COORDS = [
    (0.71, 0.53),  # sensor 1 / channel 1001
    (0.71, 0.39),  # sensor 2 / channel 1002
    (0.71, 0.23),  # sensor 3 / channel 1003
    (0.46, 0.70),  # sensor 4 / channel 1004
    (0.46, 0.56),  # sensor 5 / channel 1005
    (0.46, 0.43),  # sensor 6 / channel 1023
    (0.21, 0.89),  # sensor 7 / channel 1024
    (0.21, 0.76),  # sensor 8 / channel 1025
    (0.21, 0.62),  # sensor 9 / channel 1006
]
IDEALIZED_SOURCE_COORD = (0.89, 0.17)
PROTOCOL_VERSION = 'field_readout_train_scale'


def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else _hash_stream(stream)


def _hash_stream(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b''):
        digest.update(block)
    return digest.hexdigest()


def atomic_save(payload, path):
    temporary = path.with_suffix(path.suffix + '.partial')
    torch.save(payload, temporary)
    os.replace(temporary, path)


def make_grad_scaler(enabled):
    try:
        return torch.amp.GradScaler('cuda', enabled=enabled, init_scale=1024.0)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled, init_scale=1024.0)


def backward_step(loss, optimizer, scaler, parameters, max_norm):
    """溢出批次不更新参数；降低scale后由调用方重试同一批数据。"""
    parameters = list(parameters)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm,
                                         error_if_nonfinite=not scaler.is_enabled())
    if not torch.isfinite(norm):
        old_scale = scaler.get_scale()
        scaler.update(new_scale=old_scale * .5)
        optimizer.zero_grad(set_to_none=True)
        print(f'[AMP Overflow] skipped optimizer update; scale={old_scale:g}->{scaler.get_scale():g}; retry same batch', flush=True)
        return False
    scaler.step(optimizer)
    scaler.update()
    return True


def seed_all(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"没有内容可写：{path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def corrected_wind_channels(row: dict) -> tuple[float, float]:
    direction = to_float(row["wind_dir_1021_vdc"])
    speed = to_float(row["wind_speed_1022_vdc"])
    if "wind_channel_review" in str(row.get("quality_flag", "")):
        direction, speed = speed, direction
    return direction, speed


def wind_speed_scale(groups: dict, train_experiments: list[str]) -> float:
    values = [
        abs(corrected_wind_channels(row)[1])
        for experiment in train_experiments
        for row in groups[experiment]
        if math.isfinite(corrected_wind_channels(row)[1])
    ]
    scale = max(values, default=1.0)
    return scale if scale > 1.0e-12 else 1.0


def wind_voltage_to_uv(direction_vdc: float, speed_vdc: float, speed_scale: float,
                       direction_span: float) -> tuple[float, float]:
    # 文档正文给出 0/2.5/5/7.5 V 对应北/东/南/西，因此采用 0-10 V 一周。
    theta = 2.0 * math.pi * ((direction_vdc % direction_span) / direction_span)
    speed = speed_vdc / speed_scale
    return speed * math.sin(theta), speed * math.cos(theta)


class RealSensorFieldWindowDataset(Dataset):
    def __init__(self, groups: dict, experiments: list[str], seq_len: int, stride: int,
                 observed_count: int, mask_seed: int, speed_scale: float,
                 direction_span: float, wind_convention: str = 'legacy'):
        self.groups = groups
        self.experiments = list(experiments)
        self.seq_len = int(seq_len)
        self.visible, self.hidden = choose_visible_sensors(observed_count, mask_seed)
        self.speed_scale = float(speed_scale)
        self.direction_span = float(direction_span)
        self.wind_convention = wind_convention
        if seq_len < 2 or stride < 1 or not 0 < observed_count < len(SENSORS):
            raise ValueError('要求seq_len>=2、stride>=1且观测数在1到8之间。')
        self.index: list[tuple[str, int]] = []
        for experiment in self.experiments:
            count = len(groups[experiment])
            for start in range(0, count - self.seq_len + 1, stride):
                self.index.append((experiment, start))
        if not self.index:
            raise ValueError("没有可用时间窗口，请检查 --seq-len 与输入数据。")

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, index: int):
        experiment, start = self.index[index]
        rows = self.groups[experiment][start:start + self.seq_len]
        response = []
        wind = []
        for row in rows:
            response.append([
                to_float(row[f"gas_{sensor}_norm"]) for sensor in SENSORS
            ])
            direction_vdc, speed_vdc = corrected_wind_channels(row)
            wind.append(wind_voltage_to_uv(
                direction_vdc,
                speed_vdc,
                self.speed_scale,
                self.direction_span,
            ))
        target = torch.tensor(response, dtype=torch.float32)
        observed_mask = torch.zeros_like(target)
        observed_mask[:, self.visible] = 1.0
        observed_values = target * observed_mask
        heldout_mask = 1.0 - observed_mask
        wind_uv = torch.tensor(wind, dtype=torch.float32)
        if self.wind_convention == 'image_flow':
            # 东风向西流动；图像y向下，北风向下。因此u取负、v保持正。
            wind_uv[:, 0] *= -1
        if not torch.isfinite(target).all() or not torch.isfinite(wind_uv).all():
            raise ValueError(f'非有限输入：{experiment}, start={start}')
        return observed_values, observed_mask, wind_uv, target, heldout_mask, experiment, start


class FieldToSensorReadoutModel(nn.Module):
    def __init__(self, model_name: str, grid_size: int, embed_dim: int, depth: int,
                 modes: int, use_checkpoint: bool = True, input_fill: str = 'sparse',
                 node_features: str = 'legacy_wind'):
        super().__init__()
        self.model_name = model_name
        self.grid_size = int(grid_size)
        self.input_fill = input_fill
        self.node_features = node_features
        coords_cartesian = torch.tensor(IDEALIZED_SENSOR_COORDS, dtype=torch.float32)
        # 图像张量的 y 从上向下；模型内部坐标采用对应的图像坐标。
        coords_model = coords_cartesian.clone()
        coords_model[:, 1] = 1.0 - coords_model[:, 1]
        self.register_buffer("coords_cartesian", coords_cartesian)
        self.register_buffer("coords_model", coords_model)
        yy, xx = torch.meshgrid(torch.linspace(0, 1, grid_size), torch.linspace(0, 1, grid_size), indexing='ij')
        grid_xy = torch.stack((xx, yy), dim=-1).reshape(-1, 2)
        weights = (grid_xy[:, None, :] - coords_model[None, :, :]).square().sum(-1).clamp_min(1e-6).reciprocal()
        self.register_buffer('idw_weights', weights, persistent=False)
        self.backbone = self._build_backbone(
            model_name, embed_dim, depth, modes, use_checkpoint
        )

    def _build_backbone(self, model_name: str, embed_dim: int, depth: int,
                        modes: int, use_checkpoint: bool) -> nn.Module:
        if model_name == "lift":
            from MambaNOModule_gas import MambaNO
            return MambaNO(
                in_size=self.grid_size,
                embed_dim=embed_dim,
                depths=[2, 2, 2, 2],
                N_res_neck=6,
                d_state=16,
                use_checkpoint=use_checkpoint,
                use_lno=True,
                use_scan=True,
                use_convgru=True,
                backbone_variant="modified",
            )
        if model_name == "lmo":
            from models.LMO_Gas import LMOForGas
            return LMOForGas(
                in_channels=4,
                out_channels=1,
                img_size=self.grid_size,
                embed_dim=embed_dim,
                depth=depth,
                add_src_head=False,
            )
        if model_name == "recfno":
            from models.RecFNO_Gas import RecFNOModel, SpectralConv2d
            model = RecFNOModel(
                in_channels=4,
                out_channels=1,
                modes1=modes,
                modes2=modes,
                width=embed_dim,
            )
            # 上游 FNO2d 的第4层硬编码为40个模态；新实验统一使用显式 modes。
            model.backbone.conv3 = SpectralConv2d(
                embed_dim, embed_dim, modes, modes
            )
            return model
        if model_name == "resnet":
            from models.extra_baselines import ResNetBaseline
            return ResNetBaseline(
                in_ch=4,
                out_ch=1,
                hidden_dim=embed_dim,
                depth=depth,
            )
        raise ValueError(f"未知二维场模型：{model_name}")

    def build_grid(self, observed_values: torch.Tensor, observed_mask: torch.Tensor,
                   wind_uv: torch.Tensor) -> torch.Tensor:
        batch, steps, sensors = observed_values.shape
        size = self.grid_size
        mask_grid = observed_values.new_zeros(batch, steps, 1, size, size)
        value_grid = observed_values.new_zeros(batch, steps, 1, size, size)
        # 输入预处理对所有架构相同；隐藏值既不参与插值也不传给节点分支。
        observed_values = observed_values.masked_fill(observed_mask < 0.5, 0)
        if self.input_fill == 'idw':
            weights = self.idw_weights[None, None] * observed_mask[:, :, None, :]
            weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
            value_grid = (weights * observed_values[:, :, None, :]).sum(-1).reshape(batch, steps, 1, size, size)
        xs = torch.round(self.coords_model[:, 0] * (size - 1)).long()
        ys = torch.round(self.coords_model[:, 1] * (size - 1)).long()
        for sensor in range(sensors):
            value_grid[:, :, 0, ys[sensor], xs[sensor]] = torch.where(
                observed_mask[:, :, sensor] > 0.5, observed_values[:, :, sensor],
                value_grid[:, :, 0, ys[sensor], xs[sensor]].clone())
            mask_grid[:, :, 0, ys[sensor], xs[sensor]] = observed_mask[:, :, sensor]
        u_grid = wind_uv[:, :, 0].view(batch, steps, 1, 1, 1).expand(-1, -1, 1, size, size)
        v_grid = wind_uv[:, :, 1].view(batch, steps, 1, 1, 1).expand(-1, -1, 1, size, size)
        return torch.cat([mask_grid, value_grid, u_grid, v_grid], dim=2)

    def read_sensor_points(self, field: torch.Tensor) -> torch.Tensor:
        batch, steps, _channels, height, width = field.shape
        sample_grid = self.coords_model.mul(2.0).sub(1.0)
        sample_grid = sample_grid.view(1, 1, -1, 2).expand(batch * steps, -1, -1, -1)
        sampled = F.grid_sample(
            field.reshape(batch * steps, 1, height, width),
            sample_grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        return sampled[:, 0, 0, :].reshape(batch, steps, -1)

    def forward(self, observed_values: torch.Tensor, observed_mask: torch.Tensor,
                wind_uv: torch.Tensor, return_field: bool = False):
        observed_values = observed_values.masked_fill(observed_mask < 0.5, 0)
        grid = self.build_grid(observed_values, observed_mask, wind_uv)
        if self.model_name == "lift":
            batch = observed_values.shape[0]
            obs_pos = self.coords_model.unsqueeze(0).expand(batch, -1, -1)
            obs_mask = observed_mask[:, 0, :] > 0.5
            obs_features = torch.stack(
                [observed_values, wind_uv[:, :, :1].expand(-1, -1, len(SENSORS)),
                 wind_uv[:, :, 1:2].expand(-1, -1, len(SENSORS))],
                dim=-1,
            )
            if self.node_features == 'concentration_only':
                obs_features = F.pad(observed_values.unsqueeze(-1), (0, 2))
            raw = self.backbone(grid, obs_pos, obs_features, obs_mask)
        else:
            raw = self.backbone(grid)
        field = raw["pred_c"] if isinstance(raw, dict) else raw
        if field.dim() == 4:
            field = field.unsqueeze(1)
        points = self.read_sensor_points(field)
        return (points, field) if return_field else points


def reconstruction_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
                        loss_name: str, delta_weight: float) -> torch.Tensor:
    if loss_name == "huber":
        value = masked_huber(pred, target, mask)
    elif loss_name == "l1":
        value = masked_l1(pred, target, mask)
    elif loss_name == "mse":
        value = masked_mse(pred, target, mask)
    else:
        raise ValueError(loss_name)
    if delta_weight > 0:
        value = value + delta_weight * masked_delta_l1(pred, target, mask)
    return value


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, return_predictions=False) -> dict:
    model.eval()
    predictions, targets, masks = [], [], []
    for observed, observed_mask, wind, target, heldout_mask, *_ in loader:
        pred = model(observed.to(device), observed_mask.to(device), wind.to(device))
        predictions.append(pred.cpu())
        targets.append(target)
        masks.append(heldout_mask)
    tensors = dict(pred=torch.cat(predictions), true=torch.cat(targets), mask=torch.cat(masks))
    result = metrics(tensors['pred'], tensors['true'], tensors['mask'])
    if not all(math.isfinite(value) for value in result.values()):
        raise RuntimeError('验证/测试指标出现NaN或Inf。')
    return (result, tensors) if return_predictions else result


def train(args: argparse.Namespace) -> dict:
    seed_all(args.seed)
    if args.model in {"lift", "lmo"} and not torch.cuda.is_available():
        raise RuntimeError(f"{args.model} 依赖CUDA扫描算子，当前CUDA不可用。")
    rows = read_rows(args.input)
    groups = group_by_experiment(rows)
    train_exps, val_exps, test_exps = default_split(
        sorted(groups), args.test_ratio, args.val_ratio
    )
    response_scale = fit_response_scale(row for exp in train_exps for row in groups[exp])
    normalize_responses(rows, response_scale)
    speed_scale = wind_speed_scale(groups, train_exps)
    args.outdir.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    identity = {k: v for k, v in config.items() if k not in {'outdir', 'resume', 'batch_size', 'progress_every'}}
    identity.update(protocol=PROTOCOL_VERSION, input_sha256=file_hash(args.input),
                    init_sha256=file_hash(args.init_checkpoint) if args.init_checkpoint else '',
                    coords=IDEALIZED_SENSOR_COORDS)
    signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    latest_path = args.outdir / 'latest.pth'
    best_path = args.outdir / 'best.pth'
    if (args.outdir / 'config.json').exists():
        previous = json.loads((args.outdir / 'config.json').read_text(encoding='utf-8'))
        if previous.get('signature') != signature:
            raise ValueError('此目录已有不同配置或旧协议结果，请使用新的输出目录。')
        if not args.resume:
            raise ValueError('此目录已有运行记录；请使用 --resume 或新目录。')
    (args.outdir / 'config.json').write_text(json.dumps(dict(config, signature=signature, identity=identity), ensure_ascii=False, indent=2), encoding='utf-8')

    def dataset(experiments, stride):
        return RealSensorFieldWindowDataset(
            groups, experiments, args.seq_len, stride, args.observed_count,
            args.mask_seed, speed_scale, args.wind_direction_voltage_span,
            wind_convention=args.wind_convention,
        )

    train_ds = dataset(train_exps, args.stride)
    val_ds = dataset(val_exps, args.eval_stride)
    test_ds = dataset(test_exps, args.eval_stride)
    pin = args.device.startswith("cuda") and torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=pin)

    device = torch.device(args.device)
    model = FieldToSensorReadoutModel(
        args.model, args.grid_size, args.embed_dim, args.depth, args.modes,
        use_checkpoint=not args.no_gradient_checkpointing,
        input_fill=args.input_fill, node_features=args.node_features,
    ).to(device)
    if args.init_checkpoint is not None and not (args.resume and latest_path.exists()):
        if args.model != "lift":
            raise ValueError("--init-checkpoint 目前仅用于LIFT跨数据初始化。")
        if not args.init_checkpoint.is_file():
            raise FileNotFoundError(f"初始化checkpoint不存在：{args.init_checkpoint}")
        initial = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        state = initial.get("state_dict", initial.get("model_state", initial))
        if not isinstance(state, dict):
            raise ValueError(f"无法从checkpoint读取state_dict：{args.init_checkpoint}")
        state = {
            (key[7:] if key.startswith("module.") else key): value
            for key, value in state.items()
        }
        model.backbone.load_state_dict(state, strict=True)
        print(f"[Init] loaded LIFT backbone: {args.init_checkpoint}", flush=True)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=4, min_lr=1e-6)
    # LIFT/LMO 的 alias-free filtered activation 强制要求 FP32；RecFNO 含复数权重。
    # 仅普通实值 ResNet 使用 AMP，避免外层 autocast 改写这些模型的输入 dtype。
    amp_enabled = args.amp and device.type == "cuda" and args.model == "resnet"
    if args.amp and device.type == "cuda" and not amp_enabled:
        print(f"[AMP] disabled for {args.model}; using FP32 for operator stability", flush=True)
    scaler = make_grad_scaler(amp_enabled)
    best_val = float("inf")
    best_state = None
    no_improve = 0
    history = []
    start_epoch = 1
    best_epoch = 0
    if args.resume and latest_path.exists():
        saved = torch.load(latest_path, map_location=device, weights_only=False)
        if saved['signature'] != signature:
            raise ValueError('续训配置不匹配。')
        model.load_state_dict(saved['model_state'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        amp_enabled = saved.get('amp_enabled', amp_enabled)
        scaler = make_grad_scaler(amp_enabled)
        scaler.load_state_dict(saved['scaler'])
        start_epoch = saved['epoch'] + 1
        best_val, best_epoch, no_improve = saved['best_val'], saved['best_epoch'], saved['no_improve']
        history = saved['history']
        random.setstate(saved['python_rng'])
        torch.set_rng_state(saved['torch_rng'].cpu())
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all([s.cpu() for s in saved['cuda_rng']])
        print(f'[Resume] next_epoch={start_epoch} batch_size={args.batch_size}', flush=True)
        del saved
    print(
        f"[Data] train/val/test experiments={len(train_exps)}/{len(val_exps)}/{len(test_exps)} "
        f"windows={len(train_ds)}/{len(val_ds)}/{len(test_ds)}",
        flush=True,
    )
    print(
        f"[Model] {args.model} grid={args.grid_size} seq_len={args.seq_len} "
        f"params={sum(p.numel() for p in model.parameters()):,} device={device}",
        flush=True,
    )
    for epoch in range(start_epoch, args.epochs + 1):
        if no_improve >= args.early_stop_patience:
            break
        epoch_started = time.monotonic()
        model.train()
        losses = []
        amp_retries = 0
        for batch_index, (observed, observed_mask, wind, target, heldout_mask, *_) in enumerate(train_loader, 1):
            observed = observed.to(device, non_blocking=True)
            observed_mask = observed_mask.to(device, non_blocking=True)
            wind = wind.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            heldout_mask = heldout_mask.to(device, non_blocking=True)
            retry_count = 0
            while True:
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", enabled=amp_enabled):
                    pred = model(observed, observed_mask, wind)
                    loss = reconstruction_loss(
                        pred, target, heldout_mask, args.loss, args.delta_loss_weight
                    )
                    if args.observed_loss_weight > 0:
                        loss = loss + args.observed_loss_weight * masked_huber(pred, target, observed_mask)
                if not torch.isfinite(loss):
                    raise RuntimeError(f'非有限loss: epoch={epoch}, batch={batch_index}')
                if backward_step(loss, optimizer, scaler, model.parameters(), args.grad_clip):
                    break
                retry_count += 1
                amp_retries += 1
                del pred, loss
                if retry_count >= 8:
                    # 当前ResNet没有BN；重试不会重复更新运行均值。FP32仍异常则明确失败。
                    amp_enabled = False
                    scaler = make_grad_scaler(False)
                    print('[AMP] repeated overflow; switching ResNet to FP32 and retrying same batch', flush=True)
            losses.append(float(loss.detach().cpu()))
            if batch_index == 1 or batch_index % args.progress_every == 0 or batch_index == len(train_loader):
                print(f'[Train] epoch={epoch}/{args.epochs} batch={batch_index}/{len(train_loader)} loss={losses[-1]:.5f} elapsed={time.monotonic()-epoch_started:.0f}s', flush=True)
        val_metrics = evaluate(model, val_loader, device)
        scheduler.step(val_metrics['rmse'])
        train_loss = statistics.fmean(losses)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_mae": val_metrics["mae"],
            "val_rmse": val_metrics["rmse"],
            "val_pearson": val_metrics["pearson"],
            "lr": optimizer.param_groups[0]["lr"],
            "batch_size": args.batch_size,
            "amp_enabled": amp_enabled, "amp_retries": amp_retries,
        }
        history.append(row)
        print(
            f"epoch={epoch:03d}/{args.epochs} loss={train_loss:.6f} "
            f"val_rmse={val_metrics['rmse']:.6f} val_mae={val_metrics['mae']:.6f} "
            f"val_pearson={val_metrics['pearson']:.4f}",
            flush=True,
        )
        if val_metrics["rmse"] < best_val:
            best_val = val_metrics["rmse"]
            best_epoch = epoch
            no_improve = 0
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
            atomic_save({'model_state': best_state, 'epoch': epoch, 'signature': signature}, best_path)
            best_state = None
        elif epoch >= args.early_stop_start_epoch:
            no_improve += 1
        write_csv(args.outdir / 'history.csv', history)
        atomic_save(dict(model_state=model.state_dict(), optimizer=optimizer.state_dict(),
                         scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), amp_enabled=amp_enabled, epoch=epoch,
                         signature=signature, best_val=best_val, best_epoch=best_epoch,
                         no_improve=no_improve, history=history, python_rng=random.getstate(),
                         torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else []), latest_path)

    if not best_path.exists():
        raise RuntimeError("训练没有产生最佳权重。")
    best = torch.load(best_path, map_location='cpu', weights_only=False)
    model.load_state_dict(best['model_state'])
    best_epoch = best['epoch']
    del best
    if args.save_predictions:
        test_metrics, test_tensors = evaluate(model, test_loader, device, return_predictions=True)
        atomic_save(dict(test_tensors, signature=signature, input_sha256=identity['input_sha256'],
                         index=test_ds.index, hidden=test_ds.hidden, sensors=SENSORS), args.outdir / 'test_predictions.pt')
    else:
        test_metrics = evaluate(model, test_loader, device)
    args.outdir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.outdir / (
        f"best_{args.model}_field_obs{args.observed_count}_seed{args.seed}_mask{args.mask_seed}.pth"
    )
    payload = {
        "model_state": model.state_dict(),
        "args": {key: str(value) if isinstance(value, Path) else value
                 for key, value in vars(args).items()},
        "sensors": SENSORS,
        "sensor_coords_normalized": IDEALIZED_SENSOR_COORDS,
        "source_coord_normalized": IDEALIZED_SOURCE_COORD,
        "coordinate_provenance": "idealized_from_说明.docx_layout_figure",
        "initial_checkpoint": str(args.init_checkpoint) if args.init_checkpoint else "",
        "visible_indices": train_ds.visible,
        "hidden_indices": train_ds.hidden,
        "train_experiments": train_exps,
        "val_experiments": val_exps,
        "test_experiments": test_exps,
        "response_scale": response_scale,
        "wind_speed_scale": speed_scale,
        "wind_channel_correction": "swap_1021_1022_when_quality_flag_contains_wind_channel_review",
        "test_metrics": test_metrics,
        "protocol": PROTOCOL_VERSION, "signature": signature,
        "input_sha256": identity['input_sha256'], "best_epoch": best_epoch,
    }
    atomic_save(payload, checkpoint_path)
    write_csv(args.outdir / "history.csv", history)
    summary = {
        "model": args.model,
        "task": "2d_field_output_sensor_point_readout",
        "observed_count": args.observed_count,
        "reconstructed_count": len(train_ds.hidden),
        "seed": args.seed,
        "mask_seed": args.mask_seed,
        "grid_size": args.grid_size,
        "seq_len": args.seq_len,
        "train_windows": len(train_ds),
        "val_windows": len(val_ds),
        "test_windows": len(test_ds),
        "visible_sensors": "|".join(SENSORS[i] for i in train_ds.visible),
        "hidden_sensors": "|".join(SENSORS[i] for i in train_ds.hidden),
        "test_mae": test_metrics["mae"],
        "test_rmse": test_metrics["rmse"],
        "test_pearson": test_metrics["pearson"],
        "best_val_rmse": best_val,
        "checkpoint": str(checkpoint_path),
        "coordinate_provenance": payload["coordinate_provenance"],
        "protocol": PROTOCOL_VERSION, "input_fill": args.input_fill,
        "best_epoch": best_epoch, "batch_size": args.batch_size,
        "input_sha256": identity['input_sha256'], "signature": signature,
        "train_experiments": '|'.join(train_exps), "val_experiments": '|'.join(val_exps),
        "test_experiments": '|'.join(test_exps), "eval_stride": args.eval_stride,
        "initial_checkpoint": str(args.init_checkpoint or ''),
    }
    write_csv(args.outdir / "summary.csv", [summary])
    print("TEST " + json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="真实扩散波二维场输出—留出传感器点读出训练入口。"
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--model", choices=["lift", "lmo", "recfno", "resnet"], required=True)
    parser.add_argument("--observed-count", type=int, choices=[3, 5, 8], required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mask-seed", type=int, default=0)
    parser.add_argument("--grid-size", type=int, default=128)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--eval-stride", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--embed-dim", type=int, default=32)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--modes", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--loss", choices=["huber", "l1", "mse"], default="huber")
    parser.add_argument("--delta-loss-weight", type=float, default=0.8)
    parser.add_argument("--observed-loss-weight", type=float, default=0.05)
    parser.add_argument("--early-stop-start-epoch", type=int, default=20)
    parser.add_argument("--early-stop-patience", type=int, default=15)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--wind-direction-voltage-span", type=float, default=10.0)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument('--input-fill', choices=['sparse', 'idw'], default='idw')
    parser.add_argument('--node-features', choices=['legacy_wind', 'concentration_only'], default='concentration_only')
    parser.add_argument('--wind-convention', choices=['legacy', 'image_flow'], default='image_flow')
    parser.add_argument('--save-predictions', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--progress-every', type=int, default=25)
    args = parser.parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(f"输入CSV不存在：{args.input}")
    if args.grid_size % 8 != 0:
        raise ValueError("--grid-size 必须能被8整除。")
    if min(args.epochs, args.batch_size, args.progress_every, args.early_stop_patience) < 1:
        raise ValueError('epochs/batch-size/progress-every/patience必须为正数。')
    train(args)


if __name__ == "__main__":
    main()
