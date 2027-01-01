import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import torch
from torch.utils.data import DataLoader

from datasets.real_responses import input_digest, normalize_responses
from experiments.real_sensors.train_real_sensor_holdout import (
    RealSensorWindowDataset,
    SENSORS,
    SensorTemporalModel,
    collect_predictions,
    group_by_experiment,
    read_rows,
)


MODEL_ORDER = [
    "ours_lite", "ours_lite_v2", "lstm", "gru", "transformer",
    "resnet", "lmo", "recfno",
]
MODEL_LABELS = {
    "ours_lite": "Ours",
    "ours_lite_v2": "Ours-v2",
    "lstm": "LSTM",
    "gru": "GRU",
    "transformer": "Transformer",
    "resnet": "ResNet (temporal)",
    "lmo": "LMO (temporal)",
    "recfno": "RecFNO (temporal)",
}

DEFAULT_INPUT_CSV = (
    Path(__file__).resolve().parents[1]
    / "outputs"
    / "real_diffusion_wave"
    / "diffusion_wave_processed_wide.csv"
)


def tensor_to_list(value):
    return value.detach().cpu().flatten().tolist()


def finite_min_max(*values):
    merged = []
    for value in values:
        merged.extend(v for v in value if math.isfinite(v))
    if not merged:
        return 0.0, 1.0
    return min(merged), max(merged)


def finite_quantile(values, quantile):
    finite = sorted(value for value in values if math.isfinite(value))
    if not finite:
        raise ValueError("Cannot compute a quantile from empty finite values.")
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be between 0 and 1.")
    position = quantile * (len(finite) - 1)
    lower_index = int(math.floor(position))
    upper_index = int(math.ceil(position))
    if lower_index == upper_index:
        return finite[lower_index]
    weight = position - lower_index
    return (
        finite[lower_index] * (1.0 - weight)
        + finite[upper_index] * weight
    )


def curve_ylim_from_values(values, mode, fixed_min, fixed_max, pad_ratio, min_span):
    if mode == "auto":
        return None
    if mode == "fixed":
        if fixed_min >= fixed_max:
            raise ValueError("--curve-ymin 必须小于 --curve-ymax")
        return fixed_min, fixed_max

    lo, hi = finite_min_max(values)
    if not math.isfinite(lo) or not math.isfinite(hi):
        return None
    center = (lo + hi) / 2.0
    span = max(hi - lo, min_span)
    pad = span * pad_ratio
    return center - span / 2.0 - pad, center + span / 2.0 + pad


def to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def load_checkpoint(run_root, model, observed_count, seed, device, run_dir=None, mask_seed=None):
    if run_dir is not None:
        ckpt_path = run_dir / f"best_{model}_obs{observed_count}_seed{seed}.pth"
    elif mask_seed is not None:
        ckpt_path = (
            run_root
            / f"{model}_obs{observed_count}_seed{seed}_mask{mask_seed}"
            / f"best_{model}_obs{observed_count}_seed{seed}.pth"
        )
    else:
        ckpt_path = run_root / f"{model}_obs{observed_count}" / f"best_{model}_obs{observed_count}_seed{seed}.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"找不到 checkpoint：{ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    ckpt_args = ckpt.get("args", {})
    expected = {
        "model": model,
        "observed_count": observed_count,
        "seed": seed,
    }
    for key, expected_value in expected.items():
        if key in ckpt_args and ckpt_args[key] != expected_value:
            raise ValueError(
                f"Checkpoint metadata mismatch for {key}: "
                f"expected {expected_value!r}, got {ckpt_args[key]!r} ({ckpt_path})."
            )
    if mask_seed is not None and "mask_seed" in ckpt_args:
        if int(ckpt_args["mask_seed"]) != int(mask_seed):
            raise ValueError(
                f"Checkpoint mask_seed mismatch: expected {mask_seed}, "
                f"got {ckpt_args['mask_seed']} ({ckpt_path})."
            )
    if "sensors" in ckpt and list(ckpt["sensors"]) != list(SENSORS):
        raise ValueError(f"Checkpoint sensor order does not match the current code: {ckpt_path}")
    return ckpt_path, ckpt


def resolve_input_csv(
    requested_path, run_root, model, observed_count, seed,
    run_dir=None, mask_seed=None,
):
    requested_path = requested_path.expanduser()
    if requested_path.is_file():
        resolved = requested_path.resolve()
        print(f"[Input] {resolved}", flush=True)
        return resolved

    print(f"[Input] requested path does not exist: {requested_path}", flush=True)
    ckpt_path, ckpt = load_checkpoint(
        run_root=run_root,
        model=model,
        observed_count=observed_count,
        seed=seed,
        device=torch.device("cpu"),
        run_dir=run_dir,
        mask_seed=mask_seed,
    )
    stored_input = ckpt.get("args", {}).get("input")
    filename = requested_path.name or "diffusion_wave_processed_wide.csv"
    candidates = []
    repo_dir = Path(__file__).resolve().parents[1]

    def add_candidate(path):
        if path is None:
            return
        path = Path(path).expanduser()
        if path not in candidates:
            candidates.append(path)

    if stored_input:
        stored_path = Path(stored_input).expanduser()
        stored_candidates = [stored_path]
        if not stored_path.is_absolute():
            stored_candidates.extend([
                Path.cwd() / stored_path,
                repo_dir / stored_path,
                run_root.parent / stored_path,
            ])
        stored_existing = []
        for stored_candidate in stored_candidates:
            if stored_candidate.is_file():
                resolved = stored_candidate.resolve()
                if resolved not in stored_existing:
                    stored_existing.append(resolved)
        if len(stored_existing) == 1:
            print(
                f"[Input] recovered from checkpoint metadata: {stored_existing[0]}",
                flush=True,
            )
            return stored_existing[0]
        if len(stored_existing) > 1:
            formatted = "\n".join(f"  - {path}" for path in stored_existing)
            raise FileNotFoundError(
                "Checkpoint input metadata resolves to multiple files; pass the "
                f"intended one explicitly:\n{formatted}"
            )

    add_candidate(Path.cwd() / filename)
    add_candidate(Path.cwd() / "outputs" / "real_diffusion_wave" / filename)
    add_candidate(Path.cwd() / "runs_zhenshi" / "real_diffusion_wave" / filename)
    add_candidate(repo_dir / "outputs" / "real_diffusion_wave" / filename)
    add_candidate(repo_dir / "runs_zhenshi" / "real_diffusion_wave" / filename)
    add_candidate(run_root.parent / filename)
    add_candidate(run_root.parent.parent / filename)
    add_candidate(
        Path("data/real_diffusion_wave") / filename
    )
    add_candidate(Path("outputs/real_diffusion_wave") / filename)
    add_candidate(Path("outputs/real_diffusion_wave") / filename)

    existing = []
    for candidate in candidates:
        if candidate.is_file():
            resolved = candidate.resolve()
            if resolved not in existing:
                existing.append(resolved)

    if len(existing) == 1:
        print(
            f"[Input] recovered from checkpoint/candidate path: {existing[0]}",
            flush=True,
        )
        return existing[0]
    if len(existing) > 1:
        formatted = "\n".join(f"  - {path}" for path in existing)
        raise FileNotFoundError(
            "Multiple input CSV files were found; pass the intended one explicitly:\n"
            f"{formatted}"
        )

    checked = "\n".join(f"  - {path}" for path in candidates)
    raise FileNotFoundError(
        "Cannot locate diffusion_wave_processed_wide.csv.\n"
        f"Checkpoint inspected: {ckpt_path}\n"
        f"Checkpoint input metadata: {stored_input!r}\n"
        "Checked paths:\n"
        f"{checked}\n"
        "Locate it with:\n"
        "find outputs -type f "
        "-name diffusion_wave_processed_wide.csv -print 2>/dev/null"
    )


def validate_input_csv(input_csv):
    required_numeric = [
        "time_sec",
        "wind_dir_1021_vdc",
        "wind_speed_1022_vdc",
        *[f"gas_{sensor}_rel" for sensor in SENSORS],
    ]
    required_fields = {"experiment_id", *required_numeric}
    experiments = set()
    row_count = 0

    with input_csv.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        fieldnames = set(reader.fieldnames or [])
        missing = sorted(required_fields - fieldnames)
        if missing:
            raise ValueError(
                f"Input CSV is missing required fields {missing}: {input_csv}"
            )
        for line_number, row in enumerate(reader, start=2):
            experiment_id = (row.get("experiment_id") or "").strip()
            if not experiment_id:
                raise ValueError(
                    f"Input CSV has an empty experiment_id at line {line_number}: "
                    f"{input_csv}"
                )
            experiments.add(experiment_id)
            for field in required_numeric:
                try:
                    value = float(row[field])
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Input CSV has an invalid {field!r} value at line "
                        f"{line_number}: {row.get(field)!r}"
                    ) from exc
                if not math.isfinite(value):
                    raise ValueError(
                        f"Input CSV has a non-finite {field!r} value at line "
                        f"{line_number}: {value!r}"
                    )
            row_count += 1

    if row_count == 0:
        raise ValueError(f"Input CSV contains no data rows: {input_csv}")
    sha256 = input_digest(input_csv)
    print(
        f"[Preflight] data rows={row_count} experiments={len(experiments)} "
        f"sha256={sha256[:12]}... fields=ok | {input_csv}",
        flush=True,
    )
    return {
        "row_count": row_count,
        "experiments": sorted(experiments),
        "sha256": sha256,
    }


def preflight_checkpoints(
    run_root, model, observed_counts, seed, run_dir=None, mask_seed=None,
    sample_alignment="aligned", available_experiments=None,
):
    records = []
    required_payload_keys = {
        "model_state",
        "args",
        "sensors",
        "visible_indices",
        "hidden_indices",
        "test_experiments",
        "wind_stats",
    }
    for observed_count in observed_counts:
        ckpt_path, ckpt = load_checkpoint(
            run_root=run_root,
            model=model,
            observed_count=observed_count,
            seed=seed,
            device=torch.device("cpu"),
            run_dir=run_dir,
            mask_seed=mask_seed,
        )
        missing = sorted(required_payload_keys - set(ckpt))
        if missing:
            raise ValueError(
                f"Checkpoint is missing required keys {missing}: {ckpt_path}"
            )
        visible = list(ckpt["visible_indices"])
        hidden = list(ckpt["hidden_indices"])
        if len(visible) != observed_count:
            raise ValueError(
                f"Checkpoint obs{observed_count} contains {len(visible)} visible "
                f"sensors: {ckpt_path}"
            )
        if sorted(visible + hidden) != list(range(len(SENSORS))):
            raise ValueError(
                f"Checkpoint obs{observed_count} has an invalid sensor partition: "
                f"visible={visible}, hidden={hidden}"
            )
        args = ckpt["args"]
        required_arg_keys = {
            "model", "observed_count", "seed", "mask_seed", "seq_len",
            "eval_stride",
        }
        missing_args = sorted(required_arg_keys - set(args))
        if missing_args:
            raise ValueError(
                f"Checkpoint args are missing required fields {missing_args}: "
                f"{ckpt_path}"
            )
        seq_len = int(args.get("seq_len", 128))
        eval_stride = int(args.get("eval_stride", seq_len))
        checkpoint_mask_seed = int(args.get("mask_seed", 0))
        records.append({
            "path": ckpt_path,
            "observed_count": observed_count,
            "visible": visible,
            "hidden": hidden,
            "test_experiments": list(ckpt["test_experiments"]),
            "seq_len": seq_len,
            "eval_stride": eval_stride,
            "mask_seed": checkpoint_mask_seed,
        })
        print(
            f"[Preflight] obs{observed_count}: checkpoint=ok "
            f"visible={len(visible)} hidden={len(hidden)} "
            f"seq_len={seq_len} eval_stride={eval_stride} | {ckpt_path}",
            flush=True,
        )
        if available_experiments is not None:
            missing_experiments = sorted(
                set(ckpt["test_experiments"]) - set(available_experiments)
            )
            if missing_experiments:
                raise ValueError(
                    f"Checkpoint obs{observed_count} references test experiments "
                    f"missing from the input CSV: {missing_experiments}"
                )

    reference = records[0]
    for record in records[1:]:
        if record["test_experiments"] != reference["test_experiments"]:
            raise ValueError("The holdout checkpoints use different test experiments.")
        if (record["seq_len"], record["eval_stride"]) != (
            reference["seq_len"], reference["eval_stride"]
        ):
            raise ValueError(
                "The holdout checkpoints use different (seq_len, eval_stride)."
            )
        if record["mask_seed"] != reference["mask_seed"]:
            raise ValueError("The holdout checkpoints use different mask seeds.")

    if sample_alignment == "aligned":
        common_hidden = set(records[0]["hidden"])
        for record in records[1:]:
            common_hidden.intersection_update(record["hidden"])
        if not common_hidden:
            raise ValueError(
                "The aligned holdout settings have no common hidden sensor."
            )
    print(
        f"[Preflight] checkpoints={len(records)} alignment={sample_alignment} ok",
        flush=True,
    )
    return records


def masked_window_metrics(pred, true, mask):
    rows = []
    for i in range(pred.shape[0]):
        m = mask[i] > 0.5
        p = pred[i][m].flatten()
        t = true[i][m].flatten()
        if p.numel() == 0:
            continue
        diff = p - t
        mae = torch.mean(torch.abs(diff)).item()
        rmse = torch.sqrt(torch.mean(diff * diff)).item()
        pc = p - p.mean()
        tc = t - t.mean()
        denom = torch.sqrt(torch.sum(pc * pc) * torch.sum(tc * tc)).clamp_min(1e-12)
        pearson = (torch.sum(pc * tc) / denom).item()
        rows.append({
            "sample_index": i,
            "mae": mae,
            "rmse": rmse,
            "pearson": pearson,
        })
    return rows


def masked_global_metrics(pred, true, mask):
    selected = mask > 0.5
    predicted = pred[selected].flatten()
    measured = true[selected].flatten()
    if predicted.numel() == 0:
        raise ValueError("The test set contains no hidden-sensor response values.")
    diff = predicted - measured
    rmse = torch.sqrt(torch.mean(diff * diff)).item()
    mae = torch.mean(torch.abs(diff)).item()
    predicted_centered = predicted - predicted.mean()
    measured_centered = measured - measured.mean()
    denominator = torch.sqrt(
        torch.sum(predicted_centered * predicted_centered)
        * torch.sum(measured_centered * measured_centered)
    ).clamp_min(1.0e-12)
    pearson = (
        torch.sum(predicted_centered * measured_centered) / denominator
    ).item()
    return {
        "point_count": int(predicted.numel()),
        "rmse": rmse,
        "mae": mae,
        "pearson": pearson,
    }


def select_sample_index(pred, true, mask, sample_index, outdir, prefix):
    rows = masked_window_metrics(pred, true, mask)
    write_csv(outdir / f"{prefix}_window_metrics.csv", rows)
    if not 0 <= sample_index < pred.shape[0]:
        raise IndexError(f"sample-index={sample_index} outside {pred.shape[0]} test windows")
    return sample_index


def plot_summary(summary_csv, outdir):
    if not summary_csv.exists():
        print(f"Skip summary plot, file not found: {summary_csv}")
        return
    rows = [row for row in read_csv(summary_csv) if row.get("status") in {"done", "skipped_done", ""}]
    if not rows:
        raise ValueError(f"汇总表没有可画的完成记录：{summary_csv}")
    outdir.mkdir(parents=True, exist_ok=True)

    observed_counts = sorted({int(row["observed_count"]) for row in rows}, reverse=True)
    metrics = [
        ("test_rmse", "Test RMSE", "lower"),
        ("test_mae", "Test MAE", "lower"),
        ("test_pearson", "Test Pearson", "higher"),
    ]

    present_models = [
        model for model in MODEL_ORDER
        if any(row.get("model") == model for row in rows)
    ]
    present_models.extend(sorted({
        row.get("model", "") for row in rows
        if row.get("model") and row.get("model") not in present_models
    }))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    width = 0.8 / max(1, len(present_models))
    x = list(range(len(observed_counts)))
    for ax, (metric, title, direction) in zip(axes, metrics):
        for i, model in enumerate(present_models):
            values = []
            for obs in observed_counts:
                matched = [
                    row for row in rows
                    if row.get("model") == model and int(row["observed_count"]) == obs
                ]
                values.append(to_float(matched[0].get(metric)) if matched else float("nan"))
            center = (len(present_models) - 1) / 2.0
            offsets = [v + (i - center) * width for v in x]
            ax.bar(offsets, values, width=width, label=MODEL_LABELS.get(model, model))
        ax.set_title(f"{title} ({direction} is better)")
        ax.set_xticks(x)
        ax.set_xticklabels([str(v) for v in observed_counts])
        ax.set_xlabel("Observed sensors")
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Metric value")
    axes[-1].legend(loc="best")
    fig.savefig(outdir / "real_sensor_holdout_summary.png", dpi=220)
    plt.close(fig)


def build_test_loader(input_csv, ckpt, seq_len, batch_size):
    if ckpt.get("input_sha256") != input_digest(input_csv):
        raise ValueError("Response CSV does not match the checkpoint")
    rows = read_rows(input_csv)
    normalize_responses(rows, ckpt["response_scale"])
    groups = group_by_experiment(rows)
    test_experiments = ckpt["test_experiments"]
    visible = ckpt["visible_indices"]
    observed_count = len(visible)
    wind_stats = ckpt["wind_stats"]
    eval_stride = int(ckpt.get("args", {}).get("eval_stride", seq_len))
    dataset = RealSensorWindowDataset(
        groups=groups,
        experiments=test_experiments,
        seq_len=seq_len,
        stride=eval_stride,
        observed_count=observed_count,
        mask_seed=int(ckpt["args"].get("mask_seed", 0)),
        wind_stats=wind_stats,
    )
    dataset.visible = ckpt["visible_indices"]
    dataset.hidden = ckpt["hidden_indices"]
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0), dataset


def plot_prediction_curves(
    input_csv, run_root, outdir, model_name, observed_count, seed,
    sample_index, max_hidden, device, run_dir=None, mask_seed=None,
    curve_ylim_mode="global", curve_ymin=-1.0, curve_ymax=1.0,
    curve_ylim_pad=0.08, curve_min_span=0.25,
    scatter_scope="all",
):
    outdir.mkdir(parents=True, exist_ok=True)
    ckpt_path, ckpt = load_checkpoint(run_root, model_name, observed_count, seed, device, run_dir=run_dir, mask_seed=mask_seed)
    args = ckpt["args"]
    seq_len = int(args.get("seq_len", 128))
    hidden_dim = int(args.get("hidden_dim", 128))
    num_layers = int(args.get("num_layers", 2))
    dropout = float(args.get("dropout", 0.1))

    loader, dataset = build_test_loader(input_csv, ckpt, seq_len, batch_size=64)
    model = SensorTemporalModel(
        model_name,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    pred, true, mask = collect_predictions(model, loader, device)

    sample_index = select_sample_index(
        pred, true, mask, sample_index, outdir,
        prefix=f"{model_name}_obs{observed_count}",
    )


    hidden = ckpt["hidden_indices"][:max_hidden]
    time = list(range(pred.shape[1]))
    n = len(hidden)
    selected_curve_values = []
    for sensor_idx in hidden:
        selected_curve_values.extend(tensor_to_list(true[sample_index, :, sensor_idx]))
        selected_curve_values.extend(tensor_to_list(pred[sample_index, :, sensor_idx]))
    curve_ylim = curve_ylim_from_values(
        selected_curve_values,
        curve_ylim_mode,
        curve_ymin,
        curve_ymax,
        curve_ylim_pad,
        curve_min_span,
    )
    fig, axes = plt.subplots(n, 1, figsize=(10, max(2.2 * n, 3.5)), sharex=True, constrained_layout=True)
    if n == 1:
        axes = [axes]
    for ax, sensor_idx in zip(axes, hidden):
        sensor = SENSORS[sensor_idx]
        y_true = tensor_to_list(true[sample_index, :, sensor_idx])
        y_pred = tensor_to_list(pred[sample_index, :, sensor_idx])
        ax.plot(time, y_true, label="Measured", linewidth=2.0)
        ax.plot(time, y_pred, label="Predicted", linewidth=1.8, linestyle="--")
        ax.set_ylabel(sensor)
        if curve_ylim is not None:
            ax.set_ylim(*curve_ylim)
        ax.grid(alpha=0.25)
    axes[0].set_title(
        f"{MODEL_LABELS.get(model_name, model_name)}: hidden sensor response reconstruction "
        f"(observed={observed_count})"
    )
    axes[-1].set_xlabel("Window time index")
    axes[0].legend(loc="best")
    fig.savefig(outdir / f"curves_{model_name}_obs{observed_count}_sample{sample_index}.png", dpi=220)
    plt.close(fig)

    if scatter_scope == "all":
        values_true = tensor_to_list(true[mask > 0.5])
        values_pred = tensor_to_list(pred[mask > 0.5])
        scatter_name = f"scatter_{model_name}_obs{observed_count}_all.png"
    elif scatter_scope == "selected-window":
        sample_mask = mask[sample_index] > 0.5
        values_true = tensor_to_list(true[sample_index][sample_mask])
        values_pred = tensor_to_list(pred[sample_index][sample_mask])
        scatter_name = f"scatter_{model_name}_obs{observed_count}_sample{sample_index}.png"
    else:
        raise ValueError(f"未知 scatter_scope：{scatter_scope}")
    fig, ax = plt.subplots(figsize=(5.2, 5.2), constrained_layout=True)
    ax.scatter(values_true, values_pred, s=4, alpha=0.25)
    lo, hi = finite_min_max(values_true, values_pred)
    if math.isfinite(lo) and math.isfinite(hi):
        ax.plot([lo, hi], [lo, hi], color="black", linewidth=1.2)
    ax.set_xlabel("Measured response")
    ax.set_ylabel("Predicted response")
    ax.set_title(f"{MODEL_LABELS.get(model_name, model_name)} hidden responses")
    ax.grid(alpha=0.25)
    fig.savefig(outdir / scatter_name, dpi=220)
    plt.close(fig)

    print(f"Loaded checkpoint: {ckpt_path}")
    print(f"Wrote prediction figures to: {outdir}")


def parse_models(text):
    return [item.strip() for item in text.split(",") if item.strip()]


def parse_observed_counts(text):
    counts = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        value = int(item)
        if value <= 0 or value >= len(SENSORS):
            raise ValueError(
                f"observed count must be between 1 and {len(SENSORS) - 1}, got {value}."
            )
        if value not in counts:
            counts.append(value)
    if not counts:
        raise ValueError("At least one observed count is required.")
    return counts


def first_hidden_sensor(result, sample_index):
    if not result["hidden_indices"]:
        raise ValueError("The checkpoint does not contain any hidden sensor.")
    idx = int(min(result["hidden_indices"]))
    diff = result["pred"][sample_index, :, idx] - result["true"][sample_index, :, idx]
    return {"sensor_index": idx, "sensor": SENSORS[idx], "rmse": diff.square().mean().sqrt().item()}


def plot_holdout_configuration_comparison(
    input_csv, run_root, outdir, model_name, observed_counts, seed,
    sample_index, device, run_dir=None, mask_seed=None,
    sample_alignment="independent",
    curve_ylim_mode="global", curve_ymin=-1.0,
    curve_ymax=1.0, curve_ylim_pad=0.08, curve_min_span=0.25,
    scatter_display_quantile=1.0, scatter_density_min_count=1,
    scatter_style="points", scatter_point_size=2.2,
    scatter_point_alpha=0.075,
    dpi=450,
):
    outdir.mkdir(parents=True, exist_ok=True)
    if not 0.5 < scatter_display_quantile <= 1.0:
        raise ValueError("scatter_display_quantile must be in (0.5, 1.0].")
    if scatter_density_min_count <= 0:
        raise ValueError("scatter_density_min_count must be positive.")
    if scatter_style not in {"points", "hexbin"}:
        raise ValueError("scatter_style must be 'points' or 'hexbin'.")
    if scatter_point_size <= 0.0:
        raise ValueError("scatter_point_size must be positive.")
    if not 0.0 < scatter_point_alpha <= 1.0:
        raise ValueError("scatter_point_alpha must be in (0, 1].")
    loaded = []
    for observed_count in observed_counts:
        result = load_model_predictions(
            input_csv=input_csv,
            run_root=run_root,
            model_name=model_name,
            observed_count=observed_count,
            seed=seed,
            device=device,
            run_dir=run_dir,
            mask_seed=mask_seed,
        )
        hidden_count = len(result["hidden_indices"])
        if len(result["visible_indices"]) != observed_count:
            raise ValueError(
                f"Checkpoint obs{observed_count} contains "
                f"{len(result['visible_indices'])} visible sensors."
            )
        if observed_count + hidden_count != len(SENSORS):
            raise ValueError(
                f"Checkpoint obs{observed_count} has an invalid sensor split: "
                f"visible={observed_count}, hidden={hidden_count}, total={len(SENSORS)}."
            )
        loaded.append({
            "label": f"{observed_count}+{hidden_count}",
            "observed_count": observed_count,
            "hidden_count": hidden_count,
            "result": result,
        })

    first_result = loaded[0]["result"]
    for item in loaded[1:]:
        result = item["result"]
        if list(result["test_experiments"]) != list(first_result["test_experiments"]):
            raise ValueError("The holdout checkpoints use different test experiments.")
        if list(result["checkpoint_args"].get("sensors", SENSORS)) != list(
            first_result["checkpoint_args"].get("sensors", SENSORS)
        ):
            raise ValueError("The holdout checkpoints use different sensor orders.")
    checkpoint_mask_seeds = {
        int(item["result"]["checkpoint_args"].get("mask_seed", 0)) for item in loaded
    }
    if len(checkpoint_mask_seeds) != 1:
        raise ValueError(
            f"The holdout checkpoints use different mask seeds: {sorted(checkpoint_mask_seeds)}."
        )
    sequence_settings = {
        (
            int(item["result"]["checkpoint_args"].get("seq_len", 0)),
            int(item["result"]["checkpoint_args"].get(
                "eval_stride",
                item["result"]["checkpoint_args"].get("seq_len", 0),
            )),
        )
        for item in loaded
    }
    if len(sequence_settings) != 1:
        raise ValueError(
            f"The holdout checkpoints use different (seq_len, eval_stride): "
            f"{sorted(sequence_settings)}."
        )

    configurations = []
    if sample_alignment == "aligned":
        common_hidden = set(loaded[0]["result"]["hidden_indices"])
        for item in loaded[1:]:
            common_hidden.intersection_update(item["result"]["hidden_indices"])
        if not common_hidden:
            raise ValueError("The holdout settings have no common hidden sensor.")

        reference_item = max(loaded, key=lambda item: item["observed_count"])
        reference = reference_item["result"]
        selection_mask = torch.zeros_like(reference["mask"])
        selection_mask[:, :, sorted(common_hidden)] = 1.0
        selected_reference_index = select_sample_index(
            reference["pred"], reference["true"], selection_mask,
            sample_index, outdir,
            prefix=f"holdout_aligned_{model_name}",
        )
        selected_key = reference["dataset"].index[selected_reference_index]
        target_sensor_index = min(common_hidden)

        for item in loaded:
            result = item["result"]
            index_by_key = {key: idx for idx, key in enumerate(result["dataset"].index)}
            if selected_key not in index_by_key:
                raise ValueError(
                    f"The selected test window {selected_key!r} is missing from {item['label']}. "
                    "Check seq_len and eval_stride in the checkpoints."
                )
            picked_index = index_by_key[selected_key]
            if target_sensor_index not in result["hidden_indices"]:
                raise ValueError(
                    f"Sensor {SENSORS[target_sensor_index]} is not hidden in {item['label']}."
                )
            sensor_diff = (
                result["pred"][picked_index, :, target_sensor_index]
                - result["true"][picked_index, :, target_sensor_index]
            )
            configurations.append({
                **item,
                "sample_index": picked_index,
                "sensor": {
                    "sensor_index": target_sensor_index,
                    "sensor": SENSORS[target_sensor_index],
                    "rmse": torch.sqrt(torch.mean(sensor_diff * sensor_diff)).item(),
                },
            })
    elif sample_alignment == "independent":
        for item in loaded:
            result = item["result"]
            picked_index = select_sample_index(
                result["pred"], result["true"], result["mask"],
                sample_index, outdir,
                prefix=f"holdout_{item['label'].replace('+', 'plus')}_{model_name}",
            )
            selected_sensor = first_hidden_sensor(result, picked_index)
            configurations.append({
                **item,
                "sample_index": picked_index,
                "sensor": selected_sensor,
            })
    else:
        raise ValueError(f"Unknown sample alignment: {sample_alignment}")

    audit_rows = []
    for item in configurations:
        result = item["result"]
        picked_index = item["sample_index"]
        selected_sensor = item["sensor"]
        metric_rows = masked_window_metrics(result["pred"], result["true"], result["mask"])
        metric_by_index = {int(row["sample_index"]): row for row in metric_rows}
        selected_metrics = metric_by_index[picked_index]
        experiment, window_start = result["dataset"].index[picked_index]
        ckpt_args = result["checkpoint_args"]
        item["selected_metrics"] = selected_metrics
        item["global_metrics"] = masked_global_metrics(
            result["pred"], result["true"], result["mask"]
        )
        item["experiment"] = experiment
        item["window_start"] = window_start
        audit_rows.append({
            "configuration": item["label"],
            "observed_count": item["observed_count"],
            "hidden_count": item["hidden_count"],
            "model": model_name,
            "sample_alignment": sample_alignment,
            "sample_mode": "index",
            "sample_index": picked_index,
            "experiment": experiment,
            "window_start": window_start,
            "representative_sensor_mode": "first",
            "representative_sensor": selected_sensor["sensor"],
            "representative_sensor_rmse": selected_sensor["rmse"],
            "window_rmse_all_hidden": selected_metrics["rmse"],
            "window_mae_all_hidden": selected_metrics["mae"],
            "window_pearson_all_hidden": selected_metrics["pearson"],
            "test_point_count_all_hidden": item["global_metrics"]["point_count"],
            "test_rmse_all_hidden": item["global_metrics"]["rmse"],
            "test_mae_all_hidden": item["global_metrics"]["mae"],
            "test_pearson_all_hidden": item["global_metrics"]["pearson"],
            "checkpoint": str(result["checkpoint_path"]),
            "checkpoint_seed": ckpt_args.get("seed", ""),
            "checkpoint_mask_seed": ckpt_args.get("mask_seed", ""),
            "checkpoint_seq_len": ckpt_args.get("seq_len", ""),
            "checkpoint_eval_stride": ckpt_args.get("eval_stride", ckpt_args.get("seq_len", "")),
            "visible_sensors": ",".join(SENSORS[idx] for idx in result["visible_indices"]),
            "hidden_sensors": ",".join(SENSORS[idx] for idx in result["hidden_indices"]),
        })
        print(
            f"[Combination] {item['label']}: sample={picked_index}, "
            f"experiment={experiment}, start={window_start}, "
            f"representative_sensor={selected_sensor['sensor']}, "
            f"sensor_RMSE={selected_sensor['rmse']:.4f}, "
            f"all_hidden_RMSE={selected_metrics['rmse']:.4f}",
            flush=True,
        )

    write_csv(outdir / f"holdout_combinations_{model_name}_selection.csv", audit_rows)

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 7.0,
        "axes.titlesize": 7.0,
        "axes.labelsize": 7.0,
        "axes.titleweight": "normal",
        "legend.fontsize": 7.0,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    curve_selection_rows = []
    all_curve_values = []
    all_scatter_true = []
    all_scatter_pred = []
    for item in configurations:
        result = item["result"]
        chosen_pairs = []
        picked_index = item["sample_index"]
        for sensor_idx in result["hidden_indices"]:
            selection = (slice(picked_index, picked_index + 1), slice(None), [sensor_idx])
            rows = masked_window_metrics(
                result["pred"][selection], result["true"][selection], result["mask"][selection]
            )
            if not rows:
                raise ValueError(f"No held-out readings for {SENSORS[sensor_idx]} at window {picked_index}")
            chosen_pairs.append((int(sensor_idx), dict(rows[0], sample_index=picked_index)))

            measured = tensor_to_list(result["true"][:, :, sensor_idx])
            predicted = tensor_to_list(result["pred"][:, :, sensor_idx])
            all_scatter_true.extend(measured)
            all_scatter_pred.extend(predicted)

        item["curve_examples"] = []
        for example_rank, (sensor_idx, sensor_metrics) in enumerate(
            chosen_pairs,
            start=1,
        ):
            picked_index = int(sensor_metrics["sample_index"])
            experiment, window_start = result["dataset"].index[picked_index]
            measured = tensor_to_list(
                result["true"][picked_index, :, sensor_idx]
            )
            predicted = tensor_to_list(
                result["pred"][picked_index, :, sensor_idx]
            )
            example = {
                "sensor_index": int(sensor_idx),
                "sensor": SENSORS[sensor_idx],
                "sample_index": int(picked_index),
                "experiment": experiment,
                "window_start": window_start,
                "rank": example_rank,
                "metrics": sensor_metrics,
                "measured": measured,
                "predicted": predicted,
            }
            item["curve_examples"].append(example)
            all_curve_values.extend(measured)
            all_curve_values.extend(predicted)
            curve_selection_rows.append({
                "configuration": item["label"],
                "observed_count": item["observed_count"],
                "hidden_count": item["hidden_count"],
                "sensor": SENSORS[sensor_idx],
                "example_rank": example_rank,
                "selection_scope": sample_alignment,
                "sample_index": picked_index,
                "experiment": experiment,
                "window_start": window_start,
                "rmse": sensor_metrics["rmse"],
                "mae": sensor_metrics["mae"],
                "pearson": sensor_metrics["pearson"],
            })
        print(
            f"[Curve Examples] {item['label']}: selected "
            f"{len(item['curve_examples'])} hidden sensors, "
            f"window={picked_index}",
            flush=True,
        )

    write_csv(
        outdir / f"holdout_combinations_{model_name}_curve_selection.csv",
        curve_selection_rows,
    )

    shared_curve_ylim = curve_ylim_from_values(
        all_curve_values,
        curve_ylim_mode,
        curve_ymin,
        curve_ymax,
        curve_ylim_pad,
        curve_min_span,
    )
    if shared_curve_ylim is None:
        shared_curve_ylim = curve_ylim_from_values(
            all_curve_values,
            "global",
            curve_ymin,
            curve_ymax,
            curve_ylim_pad,
            curve_min_span,
        )
    all_scatter_values = all_scatter_true + all_scatter_pred
    scatter_lo = finite_quantile(
        all_scatter_values, 1.0 - scatter_display_quantile
    )
    scatter_hi = finite_quantile(
        all_scatter_values, scatter_display_quantile
    )
    if not math.isfinite(scatter_lo) or not math.isfinite(scatter_hi):
        raise ValueError("The selected hidden responses contain no finite values.")
    scatter_span = scatter_hi - scatter_lo
    scatter_pad = max(scatter_span * 0.05, 1.0e-3)
    scatter_limits = (scatter_lo - scatter_pad, scatter_hi + scatter_pad)

    curve_fig = plt.figure(figsize=(7.16, 3.55), facecolor="white")
    curve_grid = curve_fig.add_gridspec(
        2,
        12,
        left=0.075,
        right=0.995,
        bottom=0.18,
        top=0.95,
        hspace=0.48,
        wspace=0.24,
    )
    style_handles = [
        Line2D([0], [0], color="#1F77B4", linewidth=1.15, linestyle="-", label="Measured"),
        Line2D([0], [0], color="#F28E2B", linewidth=1.15, linestyle="--", label="Reconstructed"),
    ]
    max_time_index = max(
        len(example["measured"])
        for item in configurations
        for example in item["curve_examples"]
    ) - 1
    x_locator = MaxNLocator(nbins=5, integer=True)
    shared_xticks = [
        tick for tick in x_locator.tick_values(0, max_time_index)
        if 0 <= tick <= max_time_index
    ]
    y_locator = MaxNLocator(nbins=5)
    shared_yticks = [
        tick for tick in y_locator.tick_values(*shared_curve_ylim)
        if shared_curve_ylim[0] <= tick <= shared_curve_ylim[1]
    ]
    curve_row_axes = []
    for row_index, item in enumerate(configurations):
        examples = item["curve_examples"]
        row_axes = []
        for panel_index, example in enumerate(examples):
            if row_index == 0:
                # Center one standard-width panel within the first two slots.
                col_start = 1
                col_stop = 3
                grid_row = 0
            elif row_index == 1:
                col_start = 4 + 2 * panel_index
                col_stop = col_start + 2
                grid_row = 0
            else:
                col_start = 2 * panel_index
                col_stop = col_start + 2
                grid_row = 1
            ax = curve_fig.add_subplot(
                curve_grid[grid_row, col_start:col_stop]
            )
            row_axes.append(ax)
            time = list(range(len(example["measured"])))
            ax.plot(
                time,
                example["measured"],
                color="#1F77B4",
                linewidth=1.15,
            )
            ax.plot(
                time,
                example["predicted"],
                color="#F28E2B",
                linewidth=1.15,
                linestyle="--",
            )
            ax.set_title(
                f"Sensor {panel_index + 1}",
                pad=2.5,
                fontsize=7.0,
            )
            ax.set_xlim(0, max_time_index)
            ax.set_ylim(*shared_curve_ylim)
            ax.set_xticks(shared_xticks)
            ax.set_yticks(shared_yticks)
            ax.tick_params(
                axis="y",
                labelleft=(panel_index == 0),
                width=0.55,
                length=2.5,
            )
            ax.tick_params(axis="x", width=0.55, length=2.5)
            ax.set_facecolor("white")
            ax.set_box_aspect(0.82)
            ax.set_anchor("S" if grid_row == 0 else "N")
            ax.grid(True, color="#D9D9D9", linewidth=0.45, alpha=0.75)
            ax.set_axisbelow(True)
            for spine in ax.spines.values():
                spine.set_color("black")
                spine.set_linewidth(0.55)
        curve_row_axes.append(row_axes)
    curve_fig.canvas.draw()
    group_titles = [
        "(a) 8 observed, 1 held out",
        "(b) 5 observed, 4 held out",
        "(c) 3 observed, 6 held out",
    ]
    for row_index, (item, row_axes) in enumerate(zip(configurations, curve_row_axes)):
        row_top = max(ax.get_position().y1 for ax in row_axes)
        group_left = min(ax.get_position().x0 for ax in row_axes)
        group_right = max(ax.get_position().x1 for ax in row_axes)
        curve_fig.text(
            (group_left + group_right) / 2.0,
            row_top + (0.047 if row_index == 2 else 0.044),
            group_titles[row_index],
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="normal",
        )
    curve_fig.supxlabel("Time index", y=0.155, fontsize=7.5)
    curve_fig.supylabel("Normalized response", x=0.012, fontsize=7.5)
    curve_fig.legend(
        handles=style_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.085),
        ncol=2,
        frameon=False,
        handlelength=2.8,
        columnspacing=1.8,
    )
    curve_stem = outdir / "heldout_sensor_response_reconstruction"
    curve_fig.savefig(
        curve_stem.with_suffix(".png"), dpi=600, facecolor="white"
    )
    curve_fig.savefig(
        curve_stem.with_suffix(".pdf"), facecolor="white"
    )
    plt.close(curve_fig)

    scatter_fig, scatter_axes = plt.subplots(
        1, len(configurations),
        figsize=(4.65 * len(configurations), 4.65),
        sharex=True,
        sharey=True,
    )
    if len(configurations) == 1:
        scatter_axes = [scatter_axes]
    scatter_fig.subplots_adjust(
        left=0.075, right=0.985, bottom=0.13, top=0.91, wspace=0.24,
    )
    for col_index, (ax, item) in enumerate(zip(scatter_axes, configurations)):
        result = item["result"]
        hidden_indices = result["hidden_indices"]
        measured = tensor_to_list(result["true"][:, :, hidden_indices])
        predicted = tensor_to_list(result["pred"][:, :, hidden_indices])
        if scatter_style == "points":
            ax.scatter(
                measured,
                predicted,
                s=scatter_point_size,
                marker="o",
                facecolors="#247BAA",
                edgecolors="none",
                linewidths=0,
                alpha=scatter_point_alpha,
                rasterized=True,
                zorder=2,
            )
        else:
            ax.hexbin(
                measured,
                predicted,
                gridsize=110,
                bins="log",
                mincnt=scatter_density_min_count,
                cmap="Blues",
                linewidths=0,
                extent=(
                    scatter_limits[0],
                    scatter_limits[1],
                    scatter_limits[0],
                    scatter_limits[1],
                ),
                rasterized=True,
            )
        ax.plot(
            scatter_limits,
            scatter_limits,
            color="#222222",
            linewidth=1.2,
            zorder=3,
        )
        ax.set_xlim(*scatter_limits)
        ax.set_ylim(*scatter_limits)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(
            group_titles[col_index],
            pad=10,
            fontweight="normal",
        )
        ax.set_xlabel("Measured response")
        if col_index == 0:
            ax.set_ylabel("Predicted response")
        ax.grid(True, color="#D6DCE2", linewidth=0.7, alpha=0.7)
        ax.set_axisbelow(True)
    scatter_note = (
        f"Central {(2.0 * scatter_display_quantile - 1.0) * 100:.0f}% shown · "
        "all in-range responses included"
        if scatter_style == "points"
        else (
            f"Density view · {(1.0 - scatter_display_quantile) * 100:.1f}th–"
            f"{scatter_display_quantile * 100:.1f}th percentile range · "
            f"isolated cells below {scatter_density_min_count} points suppressed"
        )
    )
    scatter_fig.text(
        0.5,
        0.025,
        scatter_note,
        ha="center",
        va="bottom",
        fontsize=8,
        color="#5C6773",
    )
    scatter_stem = outdir / f"holdout_scatter_{model_name}_full_test"
    scatter_fig.savefig(scatter_stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    scatter_fig.savefig(scatter_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(scatter_fig)

    print(f"Wrote holdout curve figure: {curve_stem.with_suffix('.png')}")
    print(f"Wrote holdout curve figure: {curve_stem.with_suffix('.pdf')}")
    print(f"Wrote holdout scatter figure: {scatter_stem.with_suffix('.png')}")
    print(f"Wrote holdout scatter figure: {scatter_stem.with_suffix('.pdf')}")


def load_model_predictions(input_csv, run_root, model_name, observed_count, seed, device, run_dir=None, mask_seed=None):
    print(
        f"[Inference] obs{observed_count}: loading checkpoint and test windows",
        flush=True,
    )
    ckpt_path, ckpt = load_checkpoint(
        run_root, model_name, observed_count, seed, device,
        run_dir=run_dir, mask_seed=mask_seed,
    )
    args = ckpt["args"]
    seq_len = int(args.get("seq_len", 128))
    hidden_dim = int(args.get("hidden_dim", 128))
    num_layers = int(args.get("num_layers", 2))
    dropout = float(args.get("dropout", 0.1))
    loader, dataset = build_test_loader(input_csv, ckpt, seq_len, batch_size=64)
    print(
        f"[Inference] obs{observed_count}: windows={len(dataset)} "
        f"batch_size=64 device={device}",
        flush=True,
    )
    model = SensorTemporalModel(
        model_name,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    pred, true, mask = collect_predictions(model, loader, device)
    print(
        f"[Inference] obs{observed_count}: complete "
        f"prediction_shape={tuple(pred.shape)}",
        flush=True,
    )
    return {
        "model": model_name,
        "pred": pred,
        "true": true,
        "mask": mask,
        "hidden_indices": ckpt["hidden_indices"],
        "visible_indices": ckpt["visible_indices"],
        "test_experiments": ckpt["test_experiments"],
        "dataset": dataset,
        "checkpoint_path": ckpt_path,
        "checkpoint_args": args,
    }


def plot_model_comparison(
    input_csv, run_root, outdir, models, observed_count, seed,
    sample_index, max_hidden, device, run_dir=None, mask_seed=None,
    curve_ylim_mode="global", curve_ymin=-1.0, curve_ymax=1.0,
    curve_ylim_pad=0.08, curve_min_span=0.25,
    scatter_scope="all",
):
    outdir.mkdir(parents=True, exist_ok=True)
    results = []
    for model in models:
        try:
            results.append(load_model_predictions(input_csv, run_root, model, observed_count, seed, device, run_dir=run_dir, mask_seed=mask_seed))
        except FileNotFoundError as exc:
            print(f"Skip missing model {model}: {exc}")

    if len(results) < 2:
        print("可对比模型少于 2 个，跳过多模型曲线图。")
        return

    reference = results[0]
    sample_index = select_sample_index(
        reference["pred"], reference["true"], reference["mask"],
        sample_index, outdir,
        prefix=f"compare_reference_{reference['model']}_obs{observed_count}",
    )

    hidden = reference["hidden_indices"][:max_hidden]
    for result in results[1:]:
        if result["hidden_indices"][:len(hidden)] != hidden:
            raise ValueError(
                "不同模型的 hidden sensors 不一致。请确认批量训练时使用了相同的 --mask-seed。"
            )

    time = list(range(reference["pred"].shape[1]))
    n = len(hidden)
    selected_curve_values = []
    for sensor_idx in hidden:
        selected_curve_values.extend(tensor_to_list(reference["true"][sample_index, :, sensor_idx]))
        for result in results:
            selected_curve_values.extend(tensor_to_list(result["pred"][sample_index, :, sensor_idx]))
    curve_ylim = curve_ylim_from_values(
        selected_curve_values,
        curve_ylim_mode,
        curve_ymin,
        curve_ymax,
        curve_ylim_pad,
        curve_min_span,
    )
    fig, axes = plt.subplots(n, 1, figsize=(11.5, max(2.4 * n, 4.0)), sharex=True, constrained_layout=True)
    if n == 1:
        axes = [axes]
    for ax, sensor_idx in zip(axes, hidden):
        sensor = SENSORS[sensor_idx]
        measured = tensor_to_list(reference["true"][sample_index, :, sensor_idx])
        ax.plot(time, measured, label="Measured", linewidth=2.4, color="black")
        for result in results:
            pred = tensor_to_list(result["pred"][sample_index, :, sensor_idx])
            label = MODEL_LABELS.get(result["model"], result["model"])
            ax.plot(time, pred, label=label, linewidth=1.6, alpha=0.9)
        ax.set_ylabel(sensor)
        if curve_ylim is not None:
            ax.set_ylim(*curve_ylim)
        ax.grid(alpha=0.25)
    axes[0].set_title(
        f"Hidden sensor response comparison (observed={observed_count}, sample={sample_index})"
    )
    axes[-1].set_xlabel("Window time index")
    axes[0].legend(loc="best", ncol=3)
    fig.savefig(outdir / f"compare_curves_obs{observed_count}_sample{sample_index}.png", dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(results), figsize=(4.2 * len(results), 4.0), constrained_layout=True)
    if len(results) == 1:
        axes = [axes]
    for ax, result in zip(axes, results):
        if scatter_scope == "all":
            values_true = tensor_to_list(result["true"][result["mask"] > 0.5])
            values_pred = tensor_to_list(result["pred"][result["mask"] > 0.5])
        elif scatter_scope == "selected-window":
            sample_mask = result["mask"][sample_index] > 0.5
            values_true = tensor_to_list(result["true"][sample_index][sample_mask])
            values_pred = tensor_to_list(result["pred"][sample_index][sample_mask])
        else:
            raise ValueError(f"未知 scatter_scope：{scatter_scope}")
        ax.scatter(values_true, values_pred, s=3, alpha=0.18)
        lo, hi = finite_min_max(values_true, values_pred)
        ax.plot([lo, hi], [lo, hi], color="black", linewidth=1.0)
        ax.set_title(MODEL_LABELS.get(result["model"], result["model"]))
        ax.set_xlabel("Measured")
        ax.set_ylabel("Predicted")
        ax.grid(alpha=0.25)
    fig.savefig(outdir / f"compare_scatter_obs{observed_count}_{scatter_scope}.png", dpi=220)
    plt.close(fig)

    print(f"Wrote comparison figures to: {outdir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_CSV)
    parser.add_argument("--run-root", type=Path, default=Path("runs_zhenshi/real_diffusion_wave/train_holdout"))
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--outdir", type=Path, default=Path("runs_zhenshi/real_diffusion_wave/figures"))
    parser.add_argument("--summary-csv", type=Path, default=None)
    parser.add_argument("--model", default="ours_lite", choices=MODEL_ORDER)
    parser.add_argument("--compare-models", default="ours_lite,lstm,gru,transformer")
    parser.add_argument("--observed-count", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mask-seed", type=int, default=None)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--scatter-scope", choices=["selected-window", "all"], default="all")
    parser.add_argument("--max-hidden", type=int, default=4)
    parser.add_argument("--curve-ylim-mode", choices=["fixed", "global", "auto"], default="global")
    parser.add_argument("--curve-ymin", type=float, default=-1.0)
    parser.add_argument("--curve-ymax", type=float, default=1.0)
    parser.add_argument("--curve-ylim-pad", type=float, default=0.08)
    parser.add_argument("--curve-min-span", type=float, default=0.25)
    parser.add_argument(
        "--plot-holdout-combinations", action="store_true",
        help="Plot the 8+1, 5+4, and 3+6 holdout settings in one figure.",
    )
    parser.add_argument(
        "--combination-only", action="store_true",
        help="Only write the combined holdout figure and its selection audit CSV.",
    )
    parser.add_argument("--combination-observed-counts", default="8,5,3")
    parser.add_argument(
        "--combination-sample-alignment", choices=["aligned", "independent"],
        default="independent",
        help=(
            "Use the same window index per setting (independent, default), "
            "or match the release, time and representative sensor across settings."
        ),
    )
    parser.add_argument(
        "--scatter-display-quantile",
        type=float,
        default=1.0,
        help="Upper display quantile; the symmetric lower tail is clipped.",
    )
    parser.add_argument(
        "--scatter-density-min-count",
        type=int,
        default=1,
        help="Hexbin mode only: suppress density cells containing fewer points.",
    )
    parser.add_argument(
        "--scatter-style",
        choices=["points", "hexbin"],
        default="points",
        help="Render a smooth transparent point cloud (default) or a hexbin density map.",
    )
    parser.add_argument(
        "--scatter-point-size",
        type=float,
        default=2.2,
        help="Point-cloud marker area in points squared.",
    )
    parser.add_argument(
        "--scatter-point-alpha",
        type=float,
        default=0.075,
        help="Point-cloud opacity; overlapping points reveal local density.",
    )
    parser.add_argument("--figure-dpi", type=int, default=450)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    combination_counts = parse_observed_counts(args.combination_observed_counts)
    if args.run_dir is not None and (
        args.plot_holdout_combinations or args.combination_only
    ) and len(combination_counts) > 1:
        raise ValueError(
            "--run-dir points to one checkpoint directory and cannot be used for "
            "multiple holdout settings. Use --run-root for 8+1/5+4/3+6."
        )
    reference_observed_count = (
        max(combination_counts)
        if args.plot_holdout_combinations or args.combination_only
        else args.observed_count
    )
    input_csv = resolve_input_csv(
        requested_path=args.input,
        run_root=args.run_root,
        model=args.model,
        observed_count=reference_observed_count,
        seed=args.seed,
        run_dir=args.run_dir,
        mask_seed=args.mask_seed,
    )
    data_summary = validate_input_csv(input_csv)
    preflight_counts = (
        combination_counts
        if args.plot_holdout_combinations or args.combination_only
        else [args.observed_count]
    )
    preflight_checkpoints(
        run_root=args.run_root,
        model=args.model,
        observed_counts=preflight_counts,
        seed=args.seed,
        run_dir=args.run_dir,
        mask_seed=args.mask_seed,
        sample_alignment=args.combination_sample_alignment,
        available_experiments=data_summary["experiments"],
    )

    if not args.combination_only:
        summary_csv = args.summary_csv or args.run_root / "all_summary.csv"
        plot_summary(summary_csv, args.outdir)
        plot_prediction_curves(
            input_csv=input_csv,
            run_root=args.run_root,
            outdir=args.outdir,
            model_name=args.model,
            observed_count=args.observed_count,
            seed=args.seed,
            sample_index=args.sample_index,
            max_hidden=args.max_hidden,
            device=torch.device(args.device),
            run_dir=args.run_dir,
            mask_seed=args.mask_seed,
            curve_ylim_mode=args.curve_ylim_mode,
            curve_ymin=args.curve_ymin,
            curve_ymax=args.curve_ymax,
            curve_ylim_pad=args.curve_ylim_pad,
            curve_min_span=args.curve_min_span,
            scatter_scope=args.scatter_scope,
        )
        plot_model_comparison(
            input_csv=input_csv,
            run_root=args.run_root,
            outdir=args.outdir,
            models=parse_models(args.compare_models),
            observed_count=args.observed_count,
            seed=args.seed,
            sample_index=args.sample_index,
            max_hidden=args.max_hidden,
            device=torch.device(args.device),
            run_dir=args.run_dir,
            mask_seed=args.mask_seed,
            curve_ylim_mode=args.curve_ylim_mode,
            curve_ymin=args.curve_ymin,
            curve_ymax=args.curve_ymax,
            curve_ylim_pad=args.curve_ylim_pad,
            curve_min_span=args.curve_min_span,
            scatter_scope=args.scatter_scope,
        )

    if args.plot_holdout_combinations or args.combination_only:
        plot_holdout_configuration_comparison(
            input_csv=input_csv,
            run_root=args.run_root,
            outdir=args.outdir,
            model_name=args.model,
            observed_counts=combination_counts,
            seed=args.seed,
            sample_index=args.sample_index,
            device=torch.device(args.device),
            run_dir=args.run_dir,
            mask_seed=args.mask_seed,
            sample_alignment=args.combination_sample_alignment,
            curve_ylim_mode=args.curve_ylim_mode,
            curve_ymin=args.curve_ymin,
            curve_ymax=args.curve_ymax,
            curve_ylim_pad=args.curve_ylim_pad,
            curve_min_span=args.curve_min_span,
            scatter_display_quantile=args.scatter_display_quantile,
            scatter_density_min_count=args.scatter_density_min_count,
            scatter_style=args.scatter_style,
            scatter_point_size=args.scatter_point_size,
            scatter_point_alpha=args.scatter_point_alpha,
            dpi=args.figure_dpi,
        )


if __name__ == "__main__":
    main()
