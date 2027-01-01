from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from train import activate_concentration, build_loaders, build_model, forward_model


DEFAULT_DATA_ROOT = (
    "data/avbp_structured_dataset_128_sparse_1pct.h5"
)
DEFAULT_RUNS_ROOT = "runs_avbp/extended_baselines_v2"
DEFAULT_OUTDIR = "viz_mambano_avbp/extended_baselines_v2_1pct"
DEFAULT_OURS_CKPT = "runs/lift/1pct/checkpoints/best_mambano_smooth_modified_1pct.pth"


@dataclass(frozen=True)
class TrainableVizSpec:
    title: str
    name: str
    algo: str
    embed_dim: int
    depth: int


TRAINABLE_SPECS = [
    TrainableVizSpec("PFS", "pfs", "pfs", 64, 8),
    TrainableVizSpec("UNet", "unet", "unet", 48, 8),
    TrainableVizSpec("ResNet", "resnet", "resnet", 64, 10),
    TrainableVizSpec("FNO", "fno", "fno", 64, 6),
    TrainableVizSpec("DeepONet", "deeponet", "deeponet", 128, 8),
    TrainableVizSpec("CNO", "cno", "cno", 32, 3),
]

TRAINABLE_SPEC_BY_NAME = {spec.name: spec for spec in TRAINABLE_SPECS}

TRADITIONAL_METHODS = [
    ("Nearest", "nearest"),
    ("Linear", "linear"),
    ("Cubic", "cubic"),
    ("IDW", "idw"),
    ("RBF", "rbf"),
    ("GPR", "gpr"),
]


def parse_time_indices(text: str) -> list[int]:
    return [int(value.strip()) for value in text.split(",") if value.strip()]


def next_sample(loader, sample_index: int):
    for index, batch in enumerate(loader):
        if index == sample_index:
            return batch
    raise IndexError(f"sample-index={sample_index} 超出验证集长度。")


def mean_array(arr: np.ndarray) -> float:
    values = np.asarray(arr, dtype=np.float64)
    if values.size == 0:
        return float("nan")
    return float(sum(float(value) for value in values.reshape(-1).tolist()) / values.size)


def finite_values(arrays: list[np.ndarray] | tuple[np.ndarray, ...]) -> list[float]:
    values: list[float] = []
    for arr in arrays:
        for value in np.asarray(arr, dtype=np.float64).reshape(-1).tolist():
            if math.isfinite(value):
                values.append(float(value))
    return values


def percentile_arrays(arrays: list[np.ndarray] | tuple[np.ndarray, ...], percentile: float) -> float:
    values = finite_values(arrays)
    if not values:
        return 0.0
    values.sort()
    if len(values) == 1:
        return values[0]
    position = (len(values) - 1) * percentile / 100.0
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return values[lower]
    weight = position - lower
    return values[lower] * (1.0 - weight) + values[upper] * weight


def array_min_max_mean(arr: np.ndarray) -> tuple[float, float, float]:
    values = finite_values([arr])
    if not values:
        return float("nan"), float("nan"), float("nan")
    return min(values), max(values), sum(values) / len(values)


def load_state(model: torch.nn.Module, ckpt_path: Path, device: torch.device, strict: bool) -> None:
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"checkpoint 不存在: {ckpt_path}")
    blob = torch.load(str(ckpt_path), map_location=device)
    state_dict = blob.get("state_dict", blob) if isinstance(blob, dict) else blob
    cleaned = {
        key.replace("module.", "", 1) if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }
    result = model.load_state_dict(cleaned, strict=strict)
    missing = list(getattr(result, "missing_keys", []))
    unexpected = list(getattr(result, "unexpected_keys", []))
    print(f"[Load] {ckpt_path.name}: missing={len(missing)}, unexpected={len(unexpected)}")
    if strict and (missing or unexpected):
        raise RuntimeError(f"checkpoint 结构不匹配: {ckpt_path}")


def load_checkpoint_arch(ckpt_path: Path) -> dict:
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"checkpoint 不存在: {ckpt_path}")
    blob = torch.load(str(ckpt_path), map_location="cpu")
    if isinstance(blob, dict) and isinstance(blob.get("arch"), dict):
        return dict(blob["arch"])
    return {}


def build_trainable_model(
    spec: TrainableVizSpec,
    device: torch.device,
    grid_size: int,
    max_sensors: int,
    ckpt_path: Path,
) -> torch.nn.Module:
    arch = {
        "embed_dim": spec.embed_dim,
        "depth": spec.depth,
        "obs_val_in_dim": 3,
        "max_sensors": max_sensors,
        "mambano_backbone": "modified",
    }
    arch.update(load_checkpoint_arch(ckpt_path))
    arch["max_sensors"] = max_sensors
    model = build_model(spec.algo, in_ch=4, out_ch=1, grid_size=grid_size, arch=arch, device=device)
    model.eval()
    return model


def build_ours_model(
    device: torch.device,
    grid_size: int,
    max_sensors: int,
    ckpt_path: Path,
    embed_dim: int,
) -> torch.nn.Module:
    arch = {
        "embed_dim": embed_dim,
        "depth": 8,
        "conv_integration": "dw_sep",
        "lno_mode": "attn",
        "obs_val_in_dim": 3,
        "max_sensors": max_sensors,
        "mambano_backbone": "modified",
    }
    arch.update(load_checkpoint_arch(ckpt_path))
    arch["max_sensors"] = max_sensors
    model = build_model("mambano", in_ch=4, out_ch=1, grid_size=grid_size, arch=arch, device=device)
    model.eval()
    return model


def trainable_ckpt_path(runs_root: Path, spec: TrainableVizSpec) -> Path:
    return runs_root / "trainable" / "1pct" / spec.name / "checkpoints" / f"best_{spec.name}_1pct.pth"


def traditional_ckpt_path(runs_root: Path, method: str) -> Path:
    return runs_root / "traditional" / "1pct" / method / "checkpoints" / f"best_{method}_1pct.pth"


def default_traditional_args(grid_size: int) -> argparse.Namespace:
    return argparse.Namespace(
        idw_power=1.2,
        rbf_length_scale=36.0,
        rbf_ridge=1e-3,
        gpr_length_scale=36.0,
        gpr_noise=5e-3,
        eps=1e-6,
        grid_size=grid_size,
    )


def load_traditional_args(ckpt_path: Path, grid_size: int, ignore_saved_args: bool) -> argparse.Namespace:
    args = default_traditional_args(grid_size)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"传统方法配置 checkpoint 不存在: {ckpt_path}")
    if ignore_saved_args:
        return args
    blob = torch.load(str(ckpt_path), map_location="cpu")
    saved_args = blob.get("args", {}) if isinstance(blob, dict) else {}
    for key in vars(args):
        if key in saved_args:
            setattr(args, key, saved_args[key])
    return args


def traditional_predictions(
    batch,
    runs_root: Path,
    methods: list[tuple[str, str]],
    grid_size: int,
    ignore_saved_args: bool,
) -> dict[str, np.ndarray]:
    from evaluation.eval_traditional_sparse_baselines import predict_one

    conc_seq, obs_pos, val_seq, _wu, _wv, _src_mask, obs_mask = batch
    gt = conc_seq[0, :, 0].detach().cpu().numpy()
    coords = obs_pos[0, obs_mask[0].bool()].detach().cpu().numpy()
    values = val_seq[0, :, obs_mask[0].bool(), 0].detach().cpu().numpy()
    xs, ys = np.meshgrid(np.arange(grid_size, dtype=np.float32), np.arange(grid_size, dtype=np.float32))
    grid_xy = np.stack([xs.reshape(-1), ys.reshape(-1)], axis=-1)

    preds: dict[str, np.ndarray] = {}
    for title, method in methods:
        ckpt = traditional_ckpt_path(runs_root, method)
        method_args = load_traditional_args(ckpt, grid_size, ignore_saved_args)
        frames = [
            predict_one(method, coords, values[time_idx], grid_xy, grid_size, grid_size, method_args)
            for time_idx in range(gt.shape[0])
        ]
        preds[title] = np.stack(frames, axis=0)
        print(f"[Traditional] {title}: {ckpt}")
    return preds


def make_zoom_slices(gt: np.ndarray, threshold: float, pad: int) -> tuple[slice, slice]:
    ys: list[int] = []
    xs: list[int] = []
    gt_list = np.asarray(gt, dtype=np.float32).tolist()
    for frame in gt_list:
        for y, row in enumerate(frame):
            for x, value in enumerate(row):
                if float(value) > threshold:
                    ys.append(y)
                    xs.append(x)
    if not ys:
        return slice(0, gt.shape[-2]), slice(0, gt.shape[-1])
    y0 = max(0, min(ys) - pad)
    y1 = min(gt.shape[-2], max(ys) + pad + 1)
    x0 = max(0, min(xs) - pad)
    x1 = min(gt.shape[-1], max(xs) + pad + 1)
    return slice(y0, y1), slice(x0, x1)


def zoom_obs_points(
    obs_pos_px: np.ndarray,
    obs_mask: np.ndarray,
    zoom: tuple[slice, slice] | None,
) -> tuple[np.ndarray, np.ndarray]:
    points = obs_pos_px[obs_mask.astype(bool)].copy()
    if points.size == 0:
        return points[:, 0], points[:, 1]
    if zoom is None:
        return points[:, 0], points[:, 1]

    sy, sx = zoom
    x0 = sx.start or 0
    x1 = sx.stop or obs_pos_px.shape[0]
    y0 = sy.start or 0
    y1 = sy.stop or obs_pos_px.shape[0]
    keep = (points[:, 0] >= x0) & (points[:, 0] < x1) & (points[:, 1] >= y0) & (points[:, 1] < y1)
    points = points[keep]
    if points.size == 0:
        return points[:, 0], points[:, 1]
    points[:, 0] -= x0
    points[:, 1] -= y0
    return points[:, 0], points[:, 1]


def scatter_sensors(ax, obs_x: np.ndarray, obs_y: np.ndarray, size: float, alpha: float) -> None:
    if obs_x.size == 0:
        return
    ax.scatter(
        obs_x,
        obs_y,
        s=size,
        c="white",
        edgecolors="black",
        linewidths=0.08,
        alpha=alpha,
    )


def sample_rmse(pred: np.ndarray, gt: np.ndarray) -> float:
    diff = np.asarray(pred, dtype=np.float64) - np.asarray(gt, dtype=np.float64)
    if diff.size == 0:
        return float("nan")
    sq_sum = sum(float(value) for value in ((diff * diff).reshape(-1).tolist()))
    return float(math.sqrt(sq_sum / diff.size))


def sample_active_rmse(pred: np.ndarray, gt: np.ndarray, threshold: float) -> float:
    mask = gt > threshold
    if not any(bool(value) for value in mask.reshape(-1).tolist()):
        return float("nan")
    diff = np.asarray(pred[mask], dtype=np.float64) - np.asarray(gt[mask], dtype=np.float64)
    sq_sum = sum(float(value) for value in ((diff * diff).reshape(-1).tolist()))
    return float(math.sqrt(sq_sum / max(diff.size, 1)))


def print_prediction_diagnostics(preds: dict[str, np.ndarray], gt: np.ndarray, active_threshold: float) -> None:
    print("[Diagnostics] current sample prediction ranges")
    for name, pred in preds.items():
        pred_min, pred_max, pred_mean = array_min_max_mean(pred)
        print(
            f"[Diagnostics] {name:10s} "
            f"min={pred_min:.5g} max={pred_max:.5g} "
            f"mean={pred_mean:.5g} "
            f"RMSE={sample_rmse(pred, gt):.5g} "
            f"ActiveRMSE={sample_active_rmse(pred, gt, active_threshold):.5g}"
        )


def plot_time_panel(
    gt: np.ndarray,
    preds: dict[str, np.ndarray],
    obs_pos_px: np.ndarray,
    obs_mask: np.ndarray,
    time_index: int,
    out_path: Path,
    title: str,
    zoom: tuple[slice, slice] | None,
    model_pairs_per_row: int,
    sensor_size: float,
    sensor_alpha: float,
    interpolation: str,
    show_sensors: bool,
    sensor_panels: str,
    conc_vmax_source: str,
) -> None:
    names = list(preds.keys())
    if zoom is None:
        gt_frame = gt[time_index]
        pred_frames = {name: value[time_index] for name, value in preds.items()}
    else:
        sy, sx = zoom
        gt_frame = gt[time_index, sy, sx]
        pred_frames = {name: value[time_index, sy, sx] for name, value in preds.items()}

    if conc_vmax_source == "gt":
        conc_values = [gt_frame.reshape(-1)]
    elif conc_vmax_source == "all":
        conc_values = [gt_frame.reshape(-1)] + [value.reshape(-1) for value in pred_frames.values()]
    else:
        raise ValueError(f"未知 conc_vmax_source: {conc_vmax_source}")
    err_frames = {name: np.abs(value - gt_frame) for name, value in pred_frames.items()}
    conc_vmax = max(float(percentile_arrays(conc_values, 99.7)), 1e-8)
    err_vmax = max(float(percentile_arrays(list(err_frames.values()), 99.0)), 1e-8)

    groups = [names[idx : idx + model_pairs_per_row] for idx in range(0, len(names), model_pairs_per_row)]
    n_rows = len(groups)
    n_cols = 1 + 2 * model_pairs_per_row
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(1.8 * n_cols + 0.8, 1.9 * n_rows + 0.3),
        squeeze=False,
        constrained_layout=True,
    )
    obs_x, obs_y = zoom_obs_points(obs_pos_px, obs_mask, zoom)
    conc_im = None
    err_im = None
    conc_axes = []
    err_axes = []

    for row, group in enumerate(groups):
        gt_ax = axes[row, 0]
        conc_axes.append(gt_ax)
        conc_im = gt_ax.imshow(
            gt_frame,
            origin="lower",
            cmap="turbo",
            vmin=0.0,
            vmax=conc_vmax,
            interpolation=interpolation,
        )
        if show_sensors and sensor_panels == "all":
            scatter_sensors(gt_ax, obs_x, obs_y, sensor_size, sensor_alpha)
        gt_ax.set_title("GT" if row == 0 else "", fontsize=10)
        gt_ax.set_xticks([])
        gt_ax.set_yticks([])

        col = 1
        for name in group:
            pred_ax = axes[row, col]
            conc_axes.append(pred_ax)
            conc_im = pred_ax.imshow(
                pred_frames[name],
                origin="lower",
                cmap="turbo",
                vmin=0.0,
                vmax=conc_vmax,
                interpolation=interpolation,
            )
            if show_sensors and sensor_panels in {"all", "pred"}:
                scatter_sensors(pred_ax, obs_x, obs_y, sensor_size, sensor_alpha)
            pred_ax.set_title(f"{name} Pred", fontsize=10)
            pred_ax.set_xticks([])
            pred_ax.set_yticks([])

            err_ax = axes[row, col + 1]
            err_axes.append(err_ax)
            err_im = err_ax.imshow(
                err_frames[name],
                origin="lower",
                cmap="inferno",
                vmin=0.0,
                vmax=err_vmax,
                interpolation=interpolation,
            )
            err_ax.set_title(f"{name} Err", fontsize=10)
            err_ax.set_xticks([])
            err_ax.set_yticks([])
            col += 2

        while col < n_cols:
            axes[row, col].axis("off")
            col += 1

    fig.suptitle(title, fontsize=13)
    if conc_im is not None:
        fig.colorbar(conc_im, ax=conc_axes, shrink=0.82, pad=0.01, label="Concentration")
    if err_im is not None:
        fig.colorbar(err_im, ax=err_axes, shrink=0.82, pad=0.01, label="Abs Error")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".png"), dpi=260)
    fig.savefig(out_path.with_suffix(".pdf"), dpi=260)
    plt.close(fig)
    print(f"[Saved] {out_path.with_suffix('.png')}")


def plot_all_models(
    gt: np.ndarray,
    preds: dict[str, np.ndarray],
    obs_pos_px: np.ndarray,
    obs_mask: np.ndarray,
    time_indices: list[int],
    out_path: Path,
    title: str,
    zoom: tuple[slice, slice] | None,
    models_per_block: int,
    sensor_size: float,
    sensor_alpha: float,
    interpolation: str,
    show_sensors: bool,
    sensor_panels: str,
) -> None:
    names = list(preds.keys())
    if zoom is None:
        gt_plot = gt
        preds_plot = preds
    else:
        sy, sx = zoom
        gt_plot = gt[:, sy, sx]
        preds_plot = {name: value[:, sy, sx] for name, value in preds.items()}

    conc_vmax = max(float(percentile_arrays([gt_plot[time_indices]], 99.7)), 1e-8)
    err_values = [np.abs(preds_plot[name][time_indices] - gt_plot[time_indices]) for name in names]
    err_vmax = max(float(percentile_arrays(err_values, 99.0)), 1e-8)

    blocks = [names[idx : idx + models_per_block] for idx in range(0, len(names), models_per_block)]
    n_rows = len(blocks) * len(time_indices)
    n_cols = 1 + models_per_block * 2
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(1.7 * n_cols, 1.65 * n_rows),
        squeeze=False,
        constrained_layout=True,
    )
    obs_x, obs_y = zoom_obs_points(obs_pos_px, obs_mask, zoom)
    conc_im = None
    err_im = None
    conc_axes = []
    err_axes = []

    for block_idx, block_names in enumerate(blocks):
        for time_row, time_index in enumerate(time_indices):
            row = block_idx * len(time_indices) + time_row
            gt_ax = axes[row, 0]
            conc_axes.append(gt_ax)
            conc_im = gt_ax.imshow(
                gt_plot[time_index],
                origin="lower",
                cmap="turbo",
                vmin=0.0,
                vmax=conc_vmax,
                interpolation=interpolation,
            )
            if show_sensors and sensor_panels == "all":
                scatter_sensors(gt_ax, obs_x, obs_y, sensor_size, sensor_alpha)
            gt_ax.set_title("GT" if time_row == 0 else "", fontsize=9)
            gt_ax.set_ylabel(f"t={time_index}", fontsize=8)
            gt_ax.set_xticks([])
            gt_ax.set_yticks([])

            col = 1
            for name in block_names:
                pred_raw = preds_plot[name][time_index]
                err = np.abs(pred_raw - gt_plot[time_index])
                pred_ax = axes[row, col]
                conc_axes.append(pred_ax)
                conc_im = pred_ax.imshow(
                    preds_plot[name][time_index],
                    origin="lower",
                    cmap="turbo",
                    vmin=0.0,
                    vmax=conc_vmax,
                    interpolation=interpolation,
                )
                if show_sensors and sensor_panels in {"all", "pred"}:
                    scatter_sensors(pred_ax, obs_x, obs_y, sensor_size, sensor_alpha)
                pred_ax.set_title(f"{name} Pred" if time_row == 0 else "", fontsize=9)
                pred_ax.set_xticks([])
                pred_ax.set_yticks([])

                err_ax = axes[row, col + 1]
                err_axes.append(err_ax)
                err_im = err_ax.imshow(
                    err,
                    origin="lower",
                    cmap="inferno",
                    vmin=0.0,
                    vmax=err_vmax,
                    interpolation=interpolation,
                )
                err_ax.set_title(f"{name} Err" if time_row == 0 else "", fontsize=9)
                err_ax.set_xticks([])
                err_ax.set_yticks([])
                col += 2

            while col < n_cols:
                axes[row, col].axis("off")
                col += 1

    fig.suptitle(title, fontsize=12)
    if conc_im is not None:
        fig.colorbar(conc_im, ax=conc_axes, shrink=0.72, label="Concentration")
    if err_im is not None:
        fig.colorbar(err_im, ax=err_axes, shrink=0.72, label="Abs Error")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".png"), dpi=260)
    fig.savefig(out_path.with_suffix(".pdf"), dpi=260)
    plt.close(fig)
    print(f"[Saved] {out_path.with_suffix('.png')}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    parser.add_argument("--runs-root", default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--outdir", default=DEFAULT_OUTDIR)
    parser.add_argument("--sample-index", type=int, default=4)
    parser.add_argument("--time-indices", default="0,2,4,7")
    parser.add_argument("--grid-size", type=int, default=128)
    parser.add_argument("--training-samples", type=int, default=4048)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--ours-ckpt", default=DEFAULT_OURS_CKPT)
    parser.add_argument("--ours-embed-dim", type=int, default=32)
    parser.add_argument("--skip-ours", action="store_true", help="不加载 Ours，只画扩展基线。")
    parser.add_argument(
        "--skip-traditional",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="默认不加载传统插值方法；如需一起画传统方法，使用 --no-skip-traditional。",
    )
    parser.add_argument(
        "--trainable-names",
        nargs="+",
        default=[spec.name for spec in TRAINABLE_SPECS],
        choices=[spec.name for spec in TRAINABLE_SPECS],
        help="只画指定 trainable baseline，例如 --trainable-names cno fno deeponet。",
    )
    parser.add_argument("--c-activation", default="identity", choices=["identity", "sigmoid", "softplus"])
    parser.add_argument("--active-threshold", type=float, default=0.005)
    parser.add_argument("--zoom-pad", type=int, default=10)
    parser.add_argument("--models-per-block", type=int, default=3)
    parser.add_argument("--model-pairs-per-row", type=int, default=4)
    parser.add_argument("--sensor-size-full", type=float, default=1.2)
    parser.add_argument("--sensor-size-zoom", type=float, default=0.75)
    parser.add_argument("--sensor-alpha", type=float, default=0.45)
    parser.add_argument("--hide-sensors", action="store_true")
    parser.add_argument("--sensor-panels", default="pred", choices=["all", "pred", "none"])
    parser.add_argument("--interpolation", default="bilinear", choices=["nearest", "bilinear"])
    parser.add_argument("--skip-full", action="store_true")
    parser.add_argument("--skip-zoom", action="store_true")
    parser.add_argument("--allow-partial-load", action="store_true", help="允许非严格加载权重；默认严格检查结构。")
    parser.add_argument("--stacked-figure", action="store_true", help="额外输出旧版所有时间步堆叠图。")
    parser.add_argument("--conc-vmax-source", default="gt", choices=["gt", "all"])
    parser.add_argument(
        "--ignore-traditional-ckpt-args",
        action="store_true",
        help="传统方法使用脚本当前默认参数，而不是旧 checkpoint 中保存的参数。",
    )
    args = parser.parse_args()

    data_root = Path(args.data_root)
    runs_root = Path(args.runs_root)
    if not data_root.is_file():
        raise FileNotFoundError(f"数据文件不存在: {data_root}")
    if not runs_root.is_dir():
        raise FileNotFoundError(f"结果目录不存在: {runs_root}")
    if args.models_per_block <= 0:
        raise ValueError("models-per-block 必须大于 0。")
    if args.model_pairs_per_row <= 0:
        raise ValueError("model-pairs-per-row 必须大于 0。")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")
    print(f"[Data] {data_root}")
    print(f"[Runs] {runs_root}")

    _, val_loader, _ = build_loaders(
        batch_size=1,
        training_samples=args.training_samples,
        grid_size=args.grid_size,
        data_root=str(data_root),
        num_workers=args.num_workers,
        stride=args.stride,
        seq_len=args.seq_len,
    )
    batch = next_sample(val_loader, args.sample_index)
    max_sensors = int(batch[2].shape[2])

    preds: dict[str, np.ndarray] = {}
    gt_np: np.ndarray | None = None
    obs_pos_px: np.ndarray | None = None
    obs_mask_np: np.ndarray | None = None

    with torch.no_grad():
        if not args.skip_ours:
            ours_ckpt = Path(args.ours_ckpt)
            model = build_ours_model(device, args.grid_size, max_sensors, ours_ckpt, args.ours_embed_dim)
            load_state(model, ours_ckpt, device=device, strict=not args.allow_partial_load)
            pred_c, _pred_src, _src_is_logit, target, obs_bundle, *_ = forward_model(
                model,
                batch,
                device,
                need_obs_dim=3,
            )
            pred_c = torch.clamp(activate_concentration(pred_c, args.c_activation), 0.0, 1.0)
            preds["Ours"] = pred_c.detach().cpu().numpy()[0, :, 0]
            gt_np = target.detach().cpu().numpy()[0, :, 0]
            obs_pos_norm, _obs_val, obs_mask = obs_bundle
            obs_pos_px = obs_pos_norm.detach().cpu().numpy()[0].copy()
            obs_pos_px[:, 0] *= args.grid_size - 1
            obs_pos_px[:, 1] *= args.grid_size - 1
            obs_mask_np = obs_mask.detach().cpu().numpy()[0].astype(bool)
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        selected_trainable_specs = [TRAINABLE_SPEC_BY_NAME[name] for name in args.trainable_names]
        for spec in selected_trainable_specs:
            ckpt = trainable_ckpt_path(runs_root, spec)
            model = build_trainable_model(spec, device, args.grid_size, max_sensors, ckpt)
            load_state(model, ckpt, device, strict=not args.allow_partial_load)
            pred_c, _pred_src, _src_is_logit, target, obs_bundle, *_ = forward_model(
                model,
                batch,
                device,
                need_obs_dim=3,
            )
            pred_c = torch.clamp(activate_concentration(pred_c, args.c_activation), 0.0, 1.0)
            preds[spec.title] = pred_c.detach().cpu().numpy()[0, :, 0]
            if gt_np is None:
                gt_np = target.detach().cpu().numpy()[0, :, 0]
                obs_pos_norm, _obs_val, obs_mask = obs_bundle
                obs_pos_px = obs_pos_norm.detach().cpu().numpy()[0].copy()
                obs_pos_px[:, 0] *= args.grid_size - 1
                obs_pos_px[:, 1] *= args.grid_size - 1
                obs_mask_np = obs_mask.detach().cpu().numpy()[0].astype(bool)
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if not args.skip_traditional:
        preds.update(
            traditional_predictions(
                batch,
                runs_root,
                TRADITIONAL_METHODS,
                args.grid_size,
                ignore_saved_args=args.ignore_traditional_ckpt_args,
            )
        )
    assert gt_np is not None
    assert obs_pos_px is not None
    assert obs_mask_np is not None

    time_indices = [idx for idx in parse_time_indices(args.time_indices) if idx < gt_np.shape[0]]
    if not time_indices:
        raise ValueError("time-indices 中没有可用时间步。")

    outdir = Path(args.outdir)
    show_sensors = (not args.hide_sensors) and args.sensor_panels != "none"
    print_prediction_diagnostics(preds, gt_np, args.active_threshold)
    if args.stacked_figure and not args.skip_full:
        plot_all_models(
            gt=gt_np,
            preds=preds,
            obs_pos_px=obs_pos_px,
            obs_mask=obs_mask_np,
            time_indices=time_indices,
            out_path=outdir / f"sample_{args.sample_index:03d}_all_full",
            title=f"1% sparse reconstruction baselines | sample {args.sample_index} | full field",
            zoom=None,
            models_per_block=args.models_per_block,
            sensor_size=args.sensor_size_full,
            sensor_alpha=args.sensor_alpha,
            interpolation=args.interpolation,
            show_sensors=show_sensors,
            sensor_panels=args.sensor_panels,
        )
    if args.stacked_figure and not args.skip_zoom:
        plot_all_models(
            gt=gt_np,
            preds=preds,
            obs_pos_px=obs_pos_px,
            obs_mask=obs_mask_np,
            time_indices=time_indices,
            out_path=outdir / f"sample_{args.sample_index:03d}_all_zoom",
            title=f"1% sparse reconstruction baselines | sample {args.sample_index} | plume zoom",
            zoom=make_zoom_slices(gt_np, threshold=args.active_threshold, pad=args.zoom_pad),
            models_per_block=args.models_per_block,
            sensor_size=args.sensor_size_zoom,
            sensor_alpha=args.sensor_alpha,
            interpolation=args.interpolation,
            show_sensors=show_sensors,
            sensor_panels=args.sensor_panels,
        )
    if not args.skip_full:
        for time_index in time_indices:
            plot_time_panel(
                gt=gt_np,
                preds=preds,
                obs_pos_px=obs_pos_px,
                obs_mask=obs_mask_np,
                time_index=time_index,
                out_path=outdir / f"sample_{args.sample_index:03d}_t{time_index:02d}_all_full",
                title=f"1% sparse reconstruction baselines | sample {args.sample_index} | full field | t={time_index}",
                zoom=None,
                model_pairs_per_row=args.model_pairs_per_row,
                sensor_size=args.sensor_size_full,
                sensor_alpha=args.sensor_alpha,
                interpolation=args.interpolation,
                show_sensors=show_sensors,
                sensor_panels=args.sensor_panels,
                conc_vmax_source=args.conc_vmax_source,
            )
    if not args.skip_zoom:
        zoom = make_zoom_slices(gt_np, threshold=args.active_threshold, pad=args.zoom_pad)
        for time_index in time_indices:
            plot_time_panel(
                gt=gt_np,
                preds=preds,
                obs_pos_px=obs_pos_px,
                obs_mask=obs_mask_np,
                time_index=time_index,
                out_path=outdir / f"sample_{args.sample_index:03d}_t{time_index:02d}_all_zoom",
                title=f"1% sparse reconstruction baselines | sample {args.sample_index} | plume zoom | t={time_index}",
                zoom=zoom,
                model_pairs_per_row=args.model_pairs_per_row,
                sensor_size=args.sensor_size_zoom,
                sensor_alpha=args.sensor_alpha,
                interpolation=args.interpolation,
                show_sensors=show_sensors,
                sensor_panels=args.sensor_panels,
                conc_vmax_source=args.conc_vmax_source,
            )
    print(f"[Done] saved to {outdir.resolve()}")


if __name__ == "__main__":
    main()
