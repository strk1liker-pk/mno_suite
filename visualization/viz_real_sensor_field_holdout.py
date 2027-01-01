from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from datasets.real_responses import normalize_responses
from experiments.real_sensors.train_real_sensor_field_holdout import (
    FieldToSensorReadoutModel,
    RealSensorFieldWindowDataset,
    file_hash, write_csv,
    IDEALIZED_SENSOR_COORDS,
)
from experiments.real_sensors.train_real_sensor_holdout import SENSORS, group_by_experiment, metrics, read_rows


MODEL_ORDER = ["lift", "lmo", "recfno", "resnet"]
MODEL_LABELS = {"lift": "LIFT", "lmo": "LMO", "recfno": "RecFNO", "resnet": "ResNet"}
COLORS = {"lift": "#D62728", "lmo": "#1F77B4", "recfno": "#2CA02C", "resnet": "#9467BD"}


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def completed_rows(path: Path) -> list[dict]:
    rows = [row for row in read_csv(path) if row.get("status", "") in {"done", "skipped_done", ""}]
    if not rows:
        raise ValueError(f"没有完成结果：{path}")
    return rows


def plot_summary(rows: list[dict], outdir: Path) -> None:
    observed_counts = sorted({int(row["observed_count"]) for row in rows}, reverse=True)
    models = [model for model in MODEL_ORDER if any(row["model"] == model for row in rows)]
    metrics_to_plot = [
        ("test_mae", "MAE", True),
        ("test_rmse", "RMSE", True),
        ("test_pearson", "Pearson correlation", False),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.15), constrained_layout=True)
    width = 0.78 / len(models)
    x = list(range(len(observed_counts)))
    for ax, (key, title, lower_better) in zip(axes, metrics_to_plot):
        for index, model in enumerate(models):
            values = []
            for observed_count in observed_counts:
                matched = [row for row in rows if row["model"] == model and int(row["observed_count"]) == observed_count]
                values.append(
                    sum(float(row[key]) for row in matched) / len(matched)
                    if matched else float("nan")
                )
            center = (len(models) - 1) / 2.0
            offsets = [value + (index - center) * width for value in x]
            ax.bar(offsets, values, width=width, color=COLORS[model], label=MODEL_LABELS[model])
        ax.set_title(f"{title} ({'lower' if lower_better else 'higher'} is better)")
        ax.set_xticks(x, [f"{value} observed" for value in observed_counts])
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, ncol=2)
    stem = outdir / "real_field_sensor_readout_metrics"
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def checkpoint_row(rows: list[dict], model: str, observed_count: int,
                   seed: int, mask_seed: int) -> dict:
    matched = [
        row for row in rows
        if row["model"] == model
        and int(row["observed_count"]) == observed_count
        and int(row["seed"]) == seed
        and int(row["mask_seed"]) == mask_seed
    ]
    if len(matched) != 1:
        raise ValueError(
            f"需要唯一结果：{model}/obs{observed_count}/seed{seed}/mask{mask_seed}，"
            f"实际为{len(matched)}"
        )
    return matched[0]


@torch.no_grad()
def load_predictions(input_csv: Path, row: dict, device: torch.device):
    checkpoint_path = Path(row["checkpoint"])
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint不存在：{checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    args = checkpoint["args"]
    if checkpoint.get('input_sha256') and checkpoint['input_sha256'] != file_hash(input_csv):
        raise ValueError('画图CSV与训练CSV哈希不一致。')
    rows = read_rows(input_csv)
    normalize_responses(rows, checkpoint["response_scale"])
    groups = group_by_experiment(rows)
    dataset = RealSensorFieldWindowDataset(
        groups=groups,
        experiments=checkpoint["test_experiments"],
        seq_len=int(args["seq_len"]),
        stride=int(args["eval_stride"]),
        observed_count=int(args["observed_count"]),
        mask_seed=int(args["mask_seed"]),
        speed_scale=float(checkpoint["wind_speed_scale"]),
        direction_span=float(args["wind_direction_voltage_span"]),
        wind_convention=args.get('wind_convention', 'legacy'),
    )
    cached_path = checkpoint_path.parent / 'test_predictions.pt'
    if cached_path.exists() and checkpoint.get('signature'):
        cached = torch.load(cached_path, map_location='cpu', weights_only=False)
        if (cached['signature'] != checkpoint['signature'] or cached['index'] != dataset.index
                or cached['hidden'] != dataset.hidden or cached['sensors'] != SENSORS):
            raise ValueError(f'测试预测缓存身份不匹配：{cached_path}')
        measured_metrics = metrics(cached['pred'], cached['true'], cached['mask'])
        for name, value in measured_metrics.items():
            if not math.isfinite(value) or not math.isclose(value, float(row[f'test_{name}']), rel_tol=1e-5, abs_tol=1e-6):
                raise ValueError(f'{name}: 原始预测与汇总数值不一致')
        print(f'[Plot] verified raw predictions: {cached_path}', flush=True)
        return dict(model=args['model'], pred=cached['pred'], true=cached['true'], mask=cached['mask'], dataset=dataset)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    model = FieldToSensorReadoutModel(
        model_name=args["model"],
        grid_size=int(args["grid_size"]),
        embed_dim=int(args["embed_dim"]),
        depth=int(args["depth"]),
        modes=int(args["modes"]),
        use_checkpoint=False,
        input_fill=args.get('input_fill', 'sparse'), node_features=args.get('node_features', 'legacy_wind'),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    predictions, targets, masks = [], [], []
    for observed, observed_mask, wind, target, heldout_mask, *_ in loader:
        pred = model(observed.to(device), observed_mask.to(device), wind.to(device))
        predictions.append(pred.cpu())
        targets.append(target)
        masks.append(heldout_mask)
    output = {
        "model": args["model"],
        "pred": torch.cat(predictions),
        "true": torch.cat(targets),
        "mask": torch.cat(masks),
        "dataset": dataset,
    }
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return output


def report_reference_metrics(input_csv, selected_rows, outdir):
    """无需训练的参考组，诊断已有模型是否优于简单观测估计。"""
    checkpoint = torch.load(Path(selected_rows[0]['checkpoint']), map_location='cpu', weights_only=False)
    args = checkpoint['args']
    rows = read_rows(input_csv)
    normalize_responses(rows, checkpoint["response_scale"])
    groups = group_by_experiment(rows)
    coords = torch.tensor(IDEALIZED_SENSOR_COORDS)
    weights = (coords[:, None]-coords[None, :]).square().sum(-1).clamp_min(1e-6).reciprocal()
    report = []
    for split in ('val', 'test'):
        dataset = RealSensorFieldWindowDataset(groups, checkpoint[f'{split}_experiments'],
            int(args['seq_len']), int(args['eval_stride']), int(args['observed_count']),
            int(args['mask_seed']), float(checkpoint['wind_speed_scale']),
            float(args['wind_direction_voltage_span']), wind_convention=args.get('wind_convention', 'legacy'))
        observed, masks, targets, heldout = [], [], [], []
        for values, mask, wind, target, hidden, *_ in dataset:
            observed.append(values); masks.append(mask); targets.append(target); heldout.append(hidden)
        observed, mask, target, hidden = map(torch.stack, (observed, masks, targets, heldout))
        # 同一时刻的可见响应才可参与估计。
        observed = observed.masked_fill(mask < .5, 0)
        mean_pred = (observed.sum(-1, keepdim=True)/mask.sum(-1, keepdim=True).clamp_min(1)).expand_as(target)
        w = weights[None, None] * mask[:, :, None]
        w = w/w.sum(-1, keepdim=True).clamp_min(1e-12)
        idw_pred = (w*observed[:, :, None]).sum(-1)
        for name, pred in (('observed_mean', mean_pred), ('point_idw', idw_pred)):
            report.append(dict(split=split, model=name, observed_count=int(args['observed_count']),
                               seed=args['seed'], mask_seed=args['mask_seed'], **metrics(pred, target, hidden)))
    for row in selected_rows:
        reference_rmse = min(r['rmse'] for r in report if r['split']=='test' and r['model'] in ('observed_mean', 'point_idw'))
        report.append(dict(split='test', model=row['model'], observed_count=int(args['observed_count']),
            seed=args['seed'], mask_seed=args['mask_seed'],
            **{m: float(row[f'test_{m}']) for m in ('mae', 'rmse', 'pearson')},
            rmse_gain_vs_best_simple=reference_rmse-float(row['test_rmse'])))
    write_csv(outdir / f'reference_metrics_obs{args["observed_count"]}.csv', report)
    print(f'[Reference] obs{args["observed_count"]}: saved observed-mean/point-IDW comparison; no additional training', flush=True)


def plot_comparison(results: list[dict], outdir: Path, sample_index: int) -> None:
    reference = next(result for result in results if result["model"] == "lift")
    if not 0 <= sample_index < reference["pred"].shape[0]:
        raise IndexError(sample_index)
    hidden = reference["dataset"].hidden
    experiment, start = reference['dataset'].index[sample_index]
    audit = []
    for result in results:
        raw_metrics = metrics(result['pred'], result['true'], result['mask'])
        for sensor in hidden:
            shown = result['pred'][sample_index, :, sensor]
            for t, value in enumerate(shown.tolist()):
                audit.append(dict(model=result['model'], experiment=experiment, window_start=start,
                                  time_index=t, sensor=SENSORS[sensor], sample_index=sample_index,
                                  measured=float(reference['true'][sample_index, t, sensor]),
                                  raw_prediction=float(result['pred'][sample_index, t, sensor]), display_prediction=value,
                                  selection='fixed_index',
                                  **{f'full_test_{k}': v for k,v in raw_metrics.items()}))
    write_csv(outdir / f'curve_audit_obs{len(SENSORS)-len(hidden)}_result.csv', audit)
    columns = min(3, len(hidden))
    rows = math.ceil(len(hidden) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(max(6.6, 3.5 * columns), 2.5 * rows + .55), squeeze=False)
    for panel, sensor_index in enumerate(hidden):
        ax = axes[panel // columns][panel % columns]
        true = reference["true"][sample_index, :, sensor_index]
        ax.plot(true.tolist(), color="#202020", linewidth=1.7, marker='o', markersize=2.3, label="Measured")
        for result in results:
            shown = result["pred"][sample_index, :, sensor_index]
            ax.plot(
                shown.tolist(), color=COLORS[result["model"]], linewidth=1.25,
                linestyle="--" if result["model"] != "lift" else "-",
                label=MODEL_LABELS[result["model"]],
            )
        ax.set_title(f"Reconstructed sensor {panel + 1}")
        ax.set_xlabel("Time index")
        ax.set_ylabel("Normalized response")
        ax.grid(alpha=0.25)
    for panel in range(len(hidden), rows * columns):
        axes[panel // columns][panel % columns].axis("off")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .95), ncol=len(labels), frameon=False, fontsize=8)
    fig.suptitle(f"Raw predictions, test window {sample_index}", fontsize=8, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.83))
    stem = outdir / f"real_field_sensor_curves_obs{len(SENSORS)-len(hidden)}_result"
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)

    scatter_fig, scatter_axes = plt.subplots(1, len(results), figsize=(3.1 * len(results), 3.0), squeeze=False)
    all_values = torch.cat([r[key][r['mask'] > 0.5] for r in results for key in ('true','pred')])
    low, high = float(all_values.min()), float(all_values.max())
    margin = max((high-low)*0.03, 0.01)
    low, high = low-margin, high+margin
    for ax, result in zip(scatter_axes[0], results):
        mask = result["mask"] > 0.5
        true = result["true"][mask]
        pred = result["pred"][mask]
        ax.scatter(true.tolist(), pred.tolist(), s=2, alpha=0.06, edgecolors="none", color=COLORS[result["model"]], rasterized=True)
        ax.plot([low, high], [low, high], color="black", linewidth=1)
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        ax.set_aspect("equal", adjustable="box")
        raw = metrics(result["pred"], result["true"], result["mask"])
        ax.set_title(f"{MODEL_LABELS[result['model']]}\nRMSE={raw['rmse']:.3f}, r={raw['pearson']:.3f}")
        ax.set_xlabel("Measured")
        ax.grid(alpha=0.2)
    scatter_axes[0][0].set_ylabel("Predicted")
    scatter_fig.tight_layout()
    stem = outdir / f"real_field_sensor_scatter_obs{len(SENSORS)-len(hidden)}"
    scatter_fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    scatter_fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(scatter_fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="真实二维场—传感器点读出对比图。")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--observed-count", type=int, choices=[3, 5, 8], default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mask-seed", type=int, default=0)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    rows = completed_rows(args.summary)
    args.outdir.mkdir(parents=True, exist_ok=True)
    plot_summary(rows, args.outdir)
    selected_rows = [checkpoint_row(rows, model, args.observed_count, args.seed, args.mask_seed) for model in MODEL_ORDER]
    results = [load_predictions(args.input, row, torch.device(args.device)) for row in selected_rows]
    reference_index = results[0]["dataset"].index
    for result in results[1:]:
        if result["dataset"].index != reference_index or result["dataset"].hidden != results[0]["dataset"].hidden:
            raise ValueError("模型测试窗口或隐藏传感器不一致，禁止画横向对比图。")
        if not torch.equal(result['true'], results[0]['true']) or not torch.equal(result['mask'], results[0]['mask']):
            raise ValueError('模型之间真值或掩码不一致。')
    report_reference_metrics(args.input, selected_rows, args.outdir)
    plot_comparison(results, args.outdir, args.sample_index)


if __name__ == "__main__":
    main()
