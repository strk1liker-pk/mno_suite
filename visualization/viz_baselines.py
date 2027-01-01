"""
论文插图版动态浓度场重建可视化。

使用方法：
1. 修改 CONFIG 里的 DATA_PATH、checkpoint 路径、输出目录。
2. 运行：python visualization/viz_baselines.py
3. 输出目录中会同时保存 PNG 和 PDF。

预测与参考场共用浓度色标，绝对误差单独设色标。
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import rcParams
from matplotlib.colors import Normalize, PowerNorm
from torch.utils.data import DataLoader


try:
    from datasets.gas import GasDataset, collate_gas
    from models.baselines import ConvLSTM_Baseline
    from models.lno_fusion import _match_feat_dim
    from models.lmo_modular import Temporal_LMO_Modular
    from models.pinn_2d import GasPINN
except ImportError as exc:
    raise ImportError(f"项目模块导入失败，请在 mno_suite 根目录运行本脚本：{exc}") from exc


# =========================
# 1. 需要你按实际环境修改的参数
# =========================

CONFIG: dict[str, Any] = {
    "data_path": r"data/gas_dataset_samples_128_temporal.h5",

    # 输出目录。会自动创建。
    "output_dir": "viz_paper_baselines",

    # 网格大小、序列长度、验证集设置。需与训练时一致。
    "grid_size": 128,
    "seq_len": 60,
    # 推理窗口。ConvLSTM/RecFNO baseline 训练时常用 seq_len=8。
    # 设为 8 表示每个目标时刻只喂最近 8 帧，取窗口最后一帧；这对所有模型统一使用。
    # 如果想一次性喂完整序列，改为 None。
    "inference_window": 8,
    "training_samples": 1600,
    "batch_size": 1,
    "num_workers": 0,

    # 坐标范围，对应 imshow 的 extent。
    "extent": [0.0, 10.0, 0.0, 7.0],

    # 推荐版使用 4 个时间步，附录版也默认使用同一组。
    # time_dt 表示采样间隔（秒）。
    "time_indices": [12, 24, 36, 49],
    "time_dt": 0.1,

    # Plot a fixed prefix of the validation set, independent of predictions.
    "num_samples": 4,

    # 色标设置。None 表示自动统一计算。
    # 浓度色标默认基于选中样本的全部 Ground Truth。
    # 误差色标默认基于所有模型的全部误差。
    "conc_percentile": 99.5,
    "err_percentile": 98.5,
    "manual_conc_vmax": None,
    "manual_err_vmax": None,

    # 训练/验证代码中 pred_c 进入损失前使用 softplus，这里默认保持一致。
    # 可选值："softplus"、"relu"、"none"。
    "prediction_activation": "softplus",

    # 只是统一的显示映射，不改数据。err_gamma < 1 可以让小误差更明显。
    "conc_gamma": 1.0,
    "err_gamma": 0.65,

    # 是否显示稀疏观测点。
    "show_observation_points": True,

    # 保存清晰度。论文一般 300 足够，期刊排版可用 600。
    "dpi": 300,
}


# 模型配置。
# class_name 支持：ours、lmo、pinn、recfno、lstm。
# ckpt_path 指向对应模型的权重。
MODELS_TO_PLOT: dict[str, dict[str, Any]] = {
    "ours": {
        "title": "Ours",
        "class_name": "ours",
        "ckpt_path": r"checkpoints/best_mambano_1pct.pth",
        "plot_in_paper": True,
    },
    "lmo": {
        "title": "LMO",
        "class_name": "lmo",
        "ckpt_path": r"checkpoints/best_lmo_1pct.pth",
        "plot_in_paper": True,
    },
    "pinn": {
        "title": "PINN",
        "class_name": "pinn",
        "ckpt_path": r"checkpoints/best_pinn_1pct.pth",
        "plot_in_paper": True,
    },
    "recfno": {
        "title": "RecFNO",
        "class_name": "recfno",
        "ckpt_path": r"checkpoints/best_recfno_1pct.pth",
        "plot_in_paper": True,
    },
    "lstm": {
        "title": "LSTM",
        "class_name": "lstm",
        "ckpt_path": r"checkpoints/best_convlstm_1pct.pth",
        "plot_in_paper": True,
    },
}


# =========================
# 2. 绘图全局风格
# =========================

rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.linewidth": 0.7,
        "axes.unicode_minus": False,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


@dataclass
class LoadedData:
    samples: list[dict[str, Any]]
    models: dict[str, torch.nn.Module]
    model_titles: dict[str, str]
    device: torch.device


def seed_all(seed: int = 42) -> None:
    """固定随机种子，只影响样本扫描顺序，不改变模型结果。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_existing_path(path_like: str | Path) -> Path:
    """优先使用显式路径；找不到时按文件名在项目目录搜索一次。"""
    path = Path(path_like)
    if path.exists():
        return path

    candidates = list(Path.cwd().rglob(path.name))
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        raise FileNotFoundError(
            f"找到多个同名文件 {path.name}，请在 CONFIG 里填写准确路径：\n"
            + "\n".join(str(p) for p in candidates[:10])
        )
    raise FileNotFoundError(f"找不到文件：{path_like}")


def _build_model(class_name: str, grid_size: int) -> torch.nn.Module:
    """按配置创建模型，参数需要和训练时保持一致。"""
    if class_name == "ours":
        from MambaNOModule_gas import MambaNO

        return MambaNO(
            in_size=grid_size,
            embed_dim=32,
            depths=[2, 2, 2, 2],
            N_res_neck=6,
            use_lno=True,
            obs_val_in_dim=3,
        )
    if class_name == "ours_modular":
        return Temporal_LMO_Modular(
            in_ch=4,
            out_ch=1,
            grid_size=grid_size,
            embed_dim=32,
            depth=8,
            conv_integration_name="dw_sep",
            use_lno=True,
            lno_mode="attn",
            obs_val_in_dim=3,
        )
    if class_name == "lmo":
        from models.LMO_Gas import LMOForGas

        return LMOForGas(
            in_channels=4,
            out_channels=1,
            img_size=grid_size,
            embed_dim=32,
            depth=8,
            add_src_head=True,
        )
    if class_name == "pinn":
        return GasPINN(in_ch=4, out_ch=1, grid_size=grid_size, hidden_dim=128, depth=6)
    if class_name == "recfno":
        from models.RecFNO_Gas import RecFNOModel
        return RecFNOModel(in_channels=4, out_channels=1)
    if class_name == "lstm":
        return ConvLSTM_Baseline(in_ch=4, out_ch=1, hidden_dim=64)
    raise ValueError(f"未知模型类型：{class_name}")


def _load_checkpoint(model: torch.nn.Module, ckpt_path: str | Path, device: torch.device) -> None:
    ckpt_file = _resolve_existing_path(ckpt_path)
    state = torch.load(ckpt_file, map_location=device)
    state_dict = state.get("state_dict", state) if isinstance(state, dict) else state
    clean_state_dict = {
        key.replace("module.", "", 1) if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }
    model.load_state_dict(clean_state_dict, strict=True)


def _split_pred_c(output: Any) -> torch.Tensor:
    if isinstance(output, dict):
        pred = output.get("pred_c")
    else:
        pred = output
    if pred is None:
        raise RuntimeError("模型输出中没有 pred_c。")
    if pred.dim() == 4:
        pred = pred.unsqueeze(1)
    if pred.dim() != 5:
        raise RuntimeError(f"pred_c 维度应为 [B,T,C,H,W]，实际为 {tuple(pred.shape)}")
    return pred[:, :, :1]


def _forward_model(
    model: torch.nn.Module,
    batch: tuple[torch.Tensor, ...],
    device: torch.device,
    obs_val_dim: int = 3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """返回 pred_c、gt、obs_pos、obs_mask。"""
    if len(batch) != 7:
        raise RuntimeError("当前脚本针对 GasDataset 的时序 7 元组格式。")

    conc_seq, obs_pos, val_seq, wu, wv, _src_mask, obs_mask = [
        item.to(device) if torch.is_tensor(item) else item for item in batch
    ]

    batch_size, seq_len, _n_obs, _dim = val_seq.shape
    _, _, _channels, height, width = conc_seq.shape

    obs_pos_norm = obs_pos.clone()
    obs_pos_norm[..., 0] = obs_pos[..., 0] / max(1, width - 1)
    obs_pos_norm[..., 1] = obs_pos[..., 1] / max(1, height - 1)

    mask_grid = torch.zeros(batch_size, 1, height, width, device=device)
    val_grid_seq = torch.zeros(batch_size, seq_len, 1, height, width, device=device)

    for batch_idx in range(batch_size):
        valid_idx = obs_mask[batch_idx].bool()
        pos_b = obs_pos[batch_idx][valid_idx]
        if pos_b.numel() == 0:
            continue
        xs = pos_b[:, 0].clamp(0, width - 1).long()
        ys = pos_b[:, 1].clamp(0, height - 1).long()
        mask_grid[batch_idx, 0, ys, xs] = 1.0
        for time_idx in range(seq_len):
            val_grid_seq[batch_idx, time_idx, 0, ys, xs] = val_seq[
                batch_idx, time_idx, valid_idx, 0
            ]

    mask_grid_seq = mask_grid.unsqueeze(1).expand(-1, seq_len, -1, -1, -1)
    u_grid_seq = wu.view(batch_size, seq_len, 1, 1, 1).expand(-1, -1, 1, height, width)
    v_grid_seq = wv.view(batch_size, seq_len, 1, 1, 1).expand(-1, -1, 1, height, width)
    x_seq = torch.cat([mask_grid_seq, val_grid_seq, u_grid_seq, v_grid_seq], dim=2).float()
    obs_val = _match_feat_dim(val_seq, obs_val_dim).float()

    output = model(x_seq, obs_pos_norm, obs_val, obs_mask)
    return _split_pred_c(output), conc_seq, obs_pos, obs_mask


def _slice_temporal_batch(batch: tuple[torch.Tensor, ...], start: int, end: int) -> tuple[torch.Tensor, ...]:
    """按时间窗口切 batch；观测坐标和源项 mask 不随时间切。"""
    conc_seq, obs_pos, val_seq, wu, wv, src_mask, obs_mask = batch
    return (
        conc_seq[:, start:end],
        obs_pos,
        val_seq[:, start:end],
        wu[:, start:end],
        wv[:, start:end],
        src_mask,
        obs_mask,
    )


def _predict_selected_times(
    model: torch.nn.Module,
    batch: tuple[torch.Tensor, ...],
    device: torch.device,
    time_indices: list[int],
    config: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    只预测需要画图的时间步。
    如果设置 inference_window，则每个目标时刻使用同长度滑动窗口推理，避免长序列滚动失真。
    """
    full_conc_seq = batch[0]
    batch_size, seq_len, _channels, height, width = full_conc_seq.shape
    pred_np = np.full((batch_size, seq_len, height, width), np.nan, dtype=np.float32)

    window = config.get("inference_window", None)
    activation = str(config["prediction_activation"])

    if window is None:
        pred_c, gt_c, obs_pos, obs_mask = _forward_model(model, batch, device)
        pred_c = _apply_prediction_activation(pred_c, activation)
        return (
            pred_c.detach().float().cpu().numpy()[:, :, 0],
            gt_c.detach().float().cpu().numpy()[:, :, 0],
            obs_pos.detach().float().cpu().numpy(),
            obs_mask.detach().bool().cpu().numpy(),
        )

    window = int(window)
    if window <= 0:
        raise ValueError("inference_window 必须为正整数或 None。")

    gt_np = full_conc_seq.detach().float().cpu().numpy()[:, :, 0]
    obs_pos_np = None
    obs_mask_np = None

    for target_idx in time_indices:
        if target_idx >= seq_len:
            continue
        start = max(0, target_idx - window + 1)
        end = min(seq_len, start + window)
        start = max(0, end - window)
        local_idx = target_idx - start
        window_batch = _slice_temporal_batch(batch, start, end)
        pred_c, _gt_c, obs_pos, obs_mask = _forward_model(model, window_batch, device)
        pred_c = _apply_prediction_activation(pred_c, activation)
        pred_np[:, target_idx] = pred_c[:, local_idx, 0].detach().float().cpu().numpy()
        if obs_pos_np is None:
            obs_pos_np = obs_pos.detach().float().cpu().numpy()
            obs_mask_np = obs_mask.detach().bool().cpu().numpy()

    assert obs_pos_np is not None
    assert obs_mask_np is not None
    return pred_np, gt_np, obs_pos_np, obs_mask_np


def compute_error(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """计算绝对误差。这里不做平滑、不做放大、不做归一化。"""
    return np.abs(pred - gt)


def _apply_prediction_activation(pred_c: torch.Tensor, activation: str) -> torch.Tensor:
    """统一恢复训练/验证时的输出定义，不按模型区别对待。"""
    if activation == "softplus":
        return F.softplus(pred_c)
    if activation == "relu":
        return F.relu(pred_c)
    if activation == "none":
        return pred_c
    raise ValueError(f"未知 prediction_activation：{activation}")


def load_data(
    data_path: str | Path,
    model_configs: dict[str, dict[str, Any]],
    config: dict[str, Any],
) -> LoadedData:
    """
    加载数据、模型，并扫描若干验证样本。

    可改参数：
    - config["num_samples"]: number of validation examples to plot.
    - model_configs：增删模型时改这里。
    """
    seed_all(42)

    data_file = _resolve_existing_path(data_path)
    os.environ["DATA_ROOT"] = str(data_file.parent)
    os.environ["DATA_H5_HINT"] = str(data_file)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Info] 使用设备：{device}")

    dataset = GasDataset(
        which="validation",
        nf=0,
        training_samples=int(config["training_samples"]),
        s=int(config["grid_size"]),
        in_dist=True,
        data_root=str(data_file.parent),
        return_sequence=True,
        seq_len=int(config["seq_len"]),
        window_stride=int(config["seq_len"]),
    )
    loader = DataLoader(
        dataset,
        batch_size=int(config["batch_size"]),
        shuffle=False,
        num_workers=int(config["num_workers"]),
        collate_fn=collate_gas,
    )

    models: dict[str, torch.nn.Module] = {}
    titles: dict[str, str] = {}
    for key, info in model_configs.items():
        model = _build_model(info["class_name"], int(config["grid_size"])).to(device)
        _load_checkpoint(model, info["ckpt_path"], device)
        model.eval()
        models[key] = model
        titles[key] = info["title"]
        print(f"[Info] 已加载模型：{info['title']}")

    time_indices = [idx for idx in config["time_indices"] if idx < int(config["seq_len"])]
    samples: list[dict[str, Any]] = []
    scanned = 0

    with torch.no_grad():
        for batch in loader:
            if scanned >= int(config["num_samples"]):
                break

            batch_preds: dict[str, np.ndarray] = {}
            gt_np = None
            obs_pos_np = None
            obs_mask_np = None

            for key, model in models.items():
                pred_np, gt_full_np, obs_pos, obs_mask = _predict_selected_times(
                    model=model,
                    batch=batch,
                    device=device,
                    time_indices=time_indices,
                    config=config,
                )
                batch_preds[key] = pred_np
                if gt_np is None:
                    gt_np = gt_full_np
                    obs_pos_np = obs_pos
                    obs_mask_np = obs_mask

            assert gt_np is not None
            assert obs_pos_np is not None
            assert obs_mask_np is not None

            for batch_idx in range(gt_np.shape[0]):
                if scanned >= int(config["num_samples"]):
                    break
                sample = {
                    "sample_index": scanned,
                    "gt": gt_np[batch_idx],
                    "preds": {key: value[batch_idx] for key, value in batch_preds.items()},
                    "obs_pos": obs_pos_np[batch_idx],
                    "obs_mask": obs_mask_np[batch_idx],
                }
                samples.append(sample)
                scanned += 1

    for sample in samples:
        diag = []
        for key in models:
            pred = sample["preds"][key][time_indices]
            err = compute_error(pred, sample["gt"][time_indices])
            diag.append(
                f"{key}: pred=[{pred.min():.4g},{pred.max():.4g}], rmse={np.sqrt(np.mean(err**2)):.4g}"
            )
        print(f"[Diag] sample {sample['sample_index']} | " + " | ".join(diag))
    return LoadedData(samples=samples, models=models, model_titles=titles, device=device)


def get_global_color_limits(
    samples: list[dict[str, Any]],
    model_keys: list[str],
    time_indices: list[int],
    conc_percentile: float = 99.5,
    err_percentile: float = 99.0,
    manual_conc_vmax: float | None = None,
    manual_err_vmax: float | None = None,
) -> dict[str, tuple[float, float]]:
    """
    统一计算色标范围。

    可改参数：
    - conc_percentile：浓度图上限分位数，基于 Ground Truth。
    - err_percentile：误差图上限分位数，基于全部模型误差。
    - manual_*_vmax：如果你想固定论文全篇色标，可以手动填数值。
    """
    gt_values = []
    err_values = []

    for sample in samples:
        gt = sample["gt"][time_indices]
        gt_values.append(gt.reshape(-1))
        for key in model_keys:
            err = compute_error(sample["preds"][key][time_indices], gt)
            err_values.append(err.reshape(-1))

    gt_all = np.concatenate(gt_values)
    err_all = np.concatenate(err_values)

    conc_vmax = (
        float(manual_conc_vmax)
        if manual_conc_vmax is not None
        else float(np.percentile(gt_all, conc_percentile))
    )
    err_vmax = (
        float(manual_err_vmax)
        if manual_err_vmax is not None
        else float(np.percentile(err_all, err_percentile))
    )

    conc_vmax = max(conc_vmax, 1e-8)
    err_vmax = max(err_vmax, 1e-8)
    return {"concentration": (0.0, conc_vmax), "error": (0.0, err_vmax)}


def _plot_observation_points(ax: plt.Axes, sample: dict[str, Any], extent: list[float], grid_size: int) -> None:
    valid = sample["obs_mask"].astype(bool)
    obs = sample["obs_pos"][valid]
    if obs.size == 0:
        return
    x = extent[0] + obs[:, 0] / max(1, grid_size - 1) * (extent[1] - extent[0])
    y = extent[2] + obs[:, 1] / max(1, grid_size - 1) * (extent[3] - extent[2])
    ax.scatter(x, y, s=2.2, c="white", alpha=0.38, linewidths=0, zorder=5)


def _format_axis(ax: plt.Axes, row: int, n_rows: int, extent: list[float]) -> None:
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_xticks([extent[0], (extent[0] + extent[1]) / 2, extent[1]])
    ax.set_yticks([extent[2], (extent[2] + extent[3]) / 2, extent[3]])
    ax.tick_params(length=2.0, width=0.6, labelsize=7, pad=1)
    if row != n_rows - 1:
        ax.set_xticklabels([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)


def plot_comparison(
    sample: dict[str, Any],
    model_keys: list[str],
    model_titles: dict[str, str],
    time_indices: list[int],
    color_limits: dict[str, tuple[float, float]],
    config: dict[str, Any],
    layout: str,
) -> plt.Figure:
    """
    绘制对比图。

    layout:
    - "paper"：论文推荐版，GT + 每个模型预测/误差，适合正文。
    - "appendix"：附录完整对比版，信息更全，图幅更大。
    """
    extent = list(config["extent"])
    n_rows = len(time_indices)
    n_models = len(model_keys)
    n_cols = 1 + 2 * n_models

    if layout == "paper":
        fig_w = 2.0 + 1.65 * n_cols
        fig_h = 1.75 * n_rows
        title_size = 9
        row_label_size = 9
    elif layout == "appendix":
        fig_w = 2.3 + 1.9 * n_cols
        fig_h = 2.0 * n_rows
        title_size = 10
        row_label_size = 10
    else:
        raise ValueError(f"未知布局：{layout}")

    fig = plt.figure(figsize=(fig_w, fig_h), constrained_layout=False)
    width_ratios = [1.0] + [1.0, 1.0] * n_models + [0.08, 0.08]
    gs = fig.add_gridspec(
        n_rows,
        n_cols + 2,
        width_ratios=width_ratios,
        wspace=0.09,
        hspace=0.12,
    )

    conc_cmap = plt.get_cmap("turbo")
    err_cmap = plt.get_cmap("inferno")
    conc_gamma = float(config.get("conc_gamma", 1.0))
    err_gamma = float(config.get("err_gamma", 1.0))
    conc_norm = (
        Normalize(*color_limits["concentration"])
        if conc_gamma == 1.0
        else PowerNorm(gamma=conc_gamma, vmin=color_limits["concentration"][0], vmax=color_limits["concentration"][1])
    )
    err_norm = (
        Normalize(*color_limits["error"])
        if err_gamma == 1.0
        else PowerNorm(gamma=err_gamma, vmin=color_limits["error"][0], vmax=color_limits["error"][1])
    )

    conc_mappable = None
    err_mappable = None

    col_titles = ["Ground Truth"]
    for key in model_keys:
        col_titles.extend([f"{model_titles[key]} Pred.", f"{model_titles[key]} Err."])

    for row, time_idx in enumerate(time_indices):
        gt = sample["gt"][time_idx]
        time_text = f"t = {(time_idx + 1) * float(config['time_dt']):.1f} s"

        fields: list[tuple[str, np.ndarray, bool, str | None]] = [("gt", gt, False, None)]
        for key in model_keys:
            pred = sample["preds"][key][time_idx]
            err = compute_error(pred, gt)
            rmse = float(np.sqrt(np.mean(err**2)))
            fields.append((f"{key}_pred", pred, False, None))
            fields.append((f"{key}_err", err, True, f"RMSE={rmse:.4f}"))

        for col, (_name, field, is_error, metric_text) in enumerate(fields):
            ax = fig.add_subplot(gs[row, col])
            im = ax.imshow(
                field,
                extent=extent,
                origin="lower",
                cmap=err_cmap if is_error else conc_cmap,
                norm=err_norm if is_error else conc_norm,
                interpolation="bilinear",
                aspect="auto",
            )
            if is_error:
                err_mappable = im
            else:
                conc_mappable = im
            if bool(config["show_observation_points"]):
                _plot_observation_points(ax, sample, extent, int(config["grid_size"]))
            _format_axis(ax, row, n_rows, extent)
            if col != 0:
                ax.set_yticklabels([])
            if row == 0:
                ax.set_title(col_titles[col], fontsize=title_size, pad=4, fontweight="bold")
            if col == 0:
                ax.set_ylabel(time_text, fontsize=row_label_size, fontweight="bold")
            if metric_text and layout == "appendix":
                ax.text(
                    0.02,
                    0.96,
                    metric_text,
                    transform=ax.transAxes,
                    ha="left",
                    va="top",
                    fontsize=6.5,
                    color="white",
                    bbox=dict(facecolor="black", alpha=0.35, edgecolor="none", pad=1.5),
                )

    cax_conc = fig.add_subplot(gs[:, -2])
    cbar_conc = fig.colorbar(conc_mappable, cax=cax_conc)
    cbar_conc.ax.tick_params(labelsize=7, width=0.5, length=2)
    cbar_conc.set_label("Conc.", fontsize=8, labelpad=3)

    cax_err = fig.add_subplot(gs[:, -1])
    cbar_err = fig.colorbar(err_mappable, cax=cax_err)
    cbar_err.ax.tick_params(labelsize=7, width=0.5, length=2)
    cbar_err.set_label("Error", fontsize=8, labelpad=3)

    label = "Recommended layout" if layout == "paper" else "Appendix layout"
    fig.suptitle(
        f"{label} | sample {sample['sample_index']}",
        fontsize=11 if layout == "paper" else 12,
        fontweight="bold",
        y=0.995,
    )
    fig.subplots_adjust(left=0.035, right=0.985, top=0.92, bottom=0.055)
    return fig


def save_figure(fig: plt.Figure, out_path_without_suffix: str | Path, dpi: int = 300) -> None:
    """同时保存 PNG 和 PDF。"""
    out_path = Path(out_path_without_suffix)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".png"), dpi=dpi, facecolor="white")
    fig.savefig(out_path.with_suffix(".pdf"), dpi=dpi, facecolor="white")
    plt.close(fig)


def main() -> None:
    loaded = load_data(CONFIG["data_path"], MODELS_TO_PLOT, CONFIG)

    paper_model_keys = [
        key for key, info in MODELS_TO_PLOT.items() if info.get("plot_in_paper", True) and key in loaded.models
    ]
    appendix_model_keys = [key for key in MODELS_TO_PLOT.keys() if key in loaded.models]

    outdir = Path(CONFIG["output_dir"])
    time_indices = [idx for idx in CONFIG["time_indices"] if idx < int(CONFIG["seq_len"])]

    # 色标基于全部选中样本统一计算，保证同一批图之间也可比较。
    paper_limits = get_global_color_limits(
        loaded.samples,
        paper_model_keys,
        time_indices,
        conc_percentile=float(CONFIG["conc_percentile"]),
        err_percentile=float(CONFIG["err_percentile"]),
        manual_conc_vmax=CONFIG["manual_conc_vmax"],
        manual_err_vmax=CONFIG["manual_err_vmax"],
    )
    appendix_limits = get_global_color_limits(
        loaded.samples,
        appendix_model_keys,
        time_indices,
        conc_percentile=float(CONFIG["conc_percentile"]),
        err_percentile=float(CONFIG["err_percentile"]),
        manual_conc_vmax=CONFIG["manual_conc_vmax"],
        manual_err_vmax=CONFIG["manual_err_vmax"],
    )

    print(f"[Info] 正文版浓度色标：{paper_limits['concentration']}")
    print(f"[Info] 正文版误差色标：{paper_limits['error']}")

    for sample in loaded.samples:
        fig = plot_comparison(
            sample=sample,
            model_keys=paper_model_keys,
            model_titles=loaded.model_titles,
            time_indices=time_indices,
            color_limits=paper_limits,
            config=CONFIG,
            layout="paper",
        )
        save_figure(fig, outdir / "paper_recommended" / f"sample_{sample['sample_index']:03d}", CONFIG["dpi"])

        fig = plot_comparison(
            sample=sample,
            model_keys=appendix_model_keys,
            model_titles=loaded.model_titles,
            time_indices=time_indices,
            color_limits=appendix_limits,
            config=CONFIG,
            layout="appendix",
        )
        save_figure(fig, outdir / "appendix_full" / f"sample_{sample['sample_index']:03d}", CONFIG["dpi"])

    print(f"[Done] 已保存 PNG/PDF 到：{outdir.resolve()}")


if __name__ == "__main__":
    main()
