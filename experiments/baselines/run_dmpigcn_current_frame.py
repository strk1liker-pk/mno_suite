from __future__ import annotations

import argparse
import copy
import csv
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml


DEFAULT_REPO_DIR = "third_party/GasLeakagePIGCN_repo"
DEFAULT_DATA_ROOT = "data/sample_1pct.h5"
DEFAULT_OUTPUT_ROOT = "runs/simulation/dmpigcn"


LOW_SPARSE_CONFIG: dict[str, Any] = {
    "model": {
        "pigcn": {
            "hidden_dims": [128, 192, 256],
            "dropout": 0.0,
            "interpolation_k": 4,
            "interpolation_length_scale": 0.07,
        }
    },
    "training": {
        "pigcn_learning_rate": 0.0003,
        "lambda_diff": 0.0003,
        "diffusion_start_epoch": 90,
        "diffusion_warmup_epochs": 30,
        "diffusion_loss_ratio": 0.02,
        "physics_start_epoch": 100,
        "physics_warmup_epochs": 20,
        "physics_loss_ratio": 0.002,
        "data_weight_alpha": 40.0,
        "active_loss_weight": 4.0,
        "high_loss_weight": 8.0,
        "gradient_loss_weight": 0.08,
        "range_loss_weight": 0.02,
        "checkpoint_metric": "valid_active_rmse",
        "include_target_sparse_observations": True,
        "enforce_observation_consistency": True,
        "early_stopping_patience": 40,
        "record_train_image_metrics": False,
        "record_valid_image_metrics": False,
    },
}


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"config not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        payload = yaml.safe_load(file)
    if not isinstance(payload, dict):
        raise ValueError(f"config must be a YAML mapping: {path}")
    return payload


def save_yaml(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(payload, file, allow_unicode=True, sort_keys=False)


def deep_update(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_update(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    if path.stat().st_size <= 0:
        raise RuntimeError(f"{label} is empty: {path}")


def parse_time_indices(text: str) -> list[int]:
    values = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not values or min(values) < 0 or len(set(values)) != len(values):
        raise ValueError("Use distinct, nonnegative target frame indices.")
    return values


def build_config(
    base_config: dict[str, Any],
    *,
    data_root: Path,
    output_dir: Path,
    device: str,
    epochs: int,
    batch_size: int,
    target_time_indices: list[int],
) -> dict[str, Any]:
    config = deep_update(base_config, LOW_SPARSE_CONFIG)
    config["mode"] = "pigcn_train"
    config["device"] = device
    config["output_dir"] = str(output_dir)

    config.setdefault("data", {})
    config["data"]["data_root"] = str(data_root)
    config["data"]["default_sampling_ratio"] = 0.01
    config["data"]["sampling_ratios"] = [0.01]

    config.setdefault("training", {})
    config["training"]["epochs"] = int(epochs)
    config["training"]["batch_size"] = int(batch_size)
    config["training"]["history_steps_k"] = 0
    config["training"]["target_time_indices"] = list(target_time_indices)
    config["training"]["skip_ddpm_pretrain"] = True
    config["training"]["include_target_sparse_observations"] = True
    config["training"]["enforce_observation_consistency"] = True
    return config




def format_elapsed(seconds: float) -> str:
    total = max(0, int(seconds))
    hours = total // 3600
    minutes = (total % 3600) // 60
    secs = total % 60
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def compact_float(value: str | None) -> str | None:
    if value is None or value == "":
        return None
    try:
        return f"{float(value):.5g}"
    except ValueError:
        return value


def first_existing(row: dict[str, str], names: list[str]) -> str | None:
    for name in names:
        value = row.get(name)
        if value not in (None, ""):
            return value
    return None


def history_rows(history_path: Path) -> list[dict[str, str]]:
    if not history_path.is_file() or history_path.stat().st_size <= 0:
        return []
    with history_path.open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def format_history_status(row: dict[str, str], epochs: int) -> str:
    epoch = first_existing(row, ["epoch", "Epoch"]) or "?"
    fields = [
        ("train_total", ["train_total_loss", "train_total", "train_loss", "total_train_loss"]),
        ("valid_total", ["valid_total_loss", "valid_total", "valid_loss", "total_valid_loss"]),
        ("valid_rmse", ["valid_rmse", "rmse", "val_rmse"]),
        ("active_rmse", ["valid_active_rmse", "active_rmse", "val_active_rmse"]),
        ("valid_r2", ["valid_r2", "r2", "val_r2"]),
    ]
    parts = ["stage=training", f"epoch={epoch}/{epochs}"]
    for label, names in fields:
        value = compact_float(first_existing(row, names))
        if value is not None:
            parts.append(f"{label}={value}")
    return " | ".join(parts)


def print_progress_status(run_dir: Path, start_time: float, epochs: int, printed_rows: int) -> int:
    elapsed = format_elapsed(time.time() - start_time)
    history_path = run_dir / "pigcn_history.csv"
    rows = history_rows(history_path)
    if not rows:
        print(f"[Progress] elapsed={elapsed} | preparing graph samples", flush=True)
        return printed_rows

    if len(rows) > printed_rows:
        for row in rows[printed_rows:]:
            print(f"[Epoch] elapsed={elapsed} | {format_history_status(row, epochs)}", flush=True)
        return len(rows)

    print(f"[Progress] elapsed={elapsed} | {format_history_status(rows[-1], epochs)}", flush=True)
    return printed_rows


def run_checked(
    command: list[str],
    cwd: Path,
    dry_run: bool,
    progress_every: int,
    run_dir: Path,
    epochs: int,
    target_time_indices: list[int],
) -> None:
    print("[RUN] " + " ".join(command))
    if dry_run:
        return
    start_time = time.time()
    last_progress = start_time
    printed_rows = 0
    print(
        "[Stage] reading the existing H5 and preparing DM-PIGCN graph samples; "
        "epoch metrics appear after pigcn_history.csv is created",
        flush=True,
    )
    process = subprocess.Popen(
        command,
        cwd=str(cwd),
        env={
            **os.environ, "MPLBACKEND": "Agg",
            "DMPIGCN_TARGET_TIME_INDICES": ",".join(map(str, target_time_indices)),
        },
    )
    while True:
        return_code = process.poll()
        if return_code is not None:
            break
        now = time.time()
        if progress_every > 0 and now - last_progress >= progress_every:
            printed_rows = print_progress_status(
                run_dir=run_dir,
                start_time=start_time,
                epochs=epochs,
                printed_rows=printed_rows,
            )
            last_progress = now
        time.sleep(1.0)
    if return_code != 0:
        raise RuntimeError(f"command failed with code={return_code}: {' '.join(command)}")
    print_progress_status(run_dir=run_dir, start_time=start_time, epochs=epochs, printed_rows=printed_rows)


def export_outputs(run_dir: Path, checkpoint_dir: Path) -> None:
    require_file(run_dir / "pigcn_best.pt", "best DM-PIGCN checkpoint")
    require_file(run_dir / "pigcn_history.csv", "DM-PIGCN history CSV")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for label in ("best", "latest"):
        source = run_dir / f"pigcn_{label}.pt"
        if source.is_file():
            target = checkpoint_dir / f"{label}_dmpigcn.pth"
            with source.open("rb") as src, target.open("xb") as dest:
                shutil.copyfileobj(src, dest)
            print(f"[Export] {target}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a current-frame DM-PIGCN baseline (1% sampling).")
    parser.add_argument("--repo-dir", default=DEFAULT_REPO_DIR)
    parser.add_argument("--base-config", default=None)
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    parser.add_argument("--outdir", "--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--ddpm-checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--target-time-indices", default="0,2,4,7")
    parser.add_argument("--progress-every", type=int, default=15)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_dir = Path(args.repo_dir).resolve()
    if not repo_dir.is_dir():
        raise FileNotFoundError(f"DM-PIGCN repo not found: {repo_dir}")

    base_config = Path(args.base_config).resolve() if args.base_config else repo_dir / "config.yaml"
    data_root = Path(args.data_root).resolve()
    run_dir = Path(args.outdir).resolve()
    checkpoint_dir = args.checkpoint_dir.resolve() if args.checkpoint_dir else run_dir / "checkpoints"
    ddpm_checkpoint = args.ddpm_checkpoint.resolve()
    require_file(repo_dir / "main.py", "DM-PIGCN training entry point")

    require_file(base_config, "base config")
    require_file(data_root, "1pct sparse dataset")
    require_file(ddpm_checkpoint, "DDPM prior checkpoint")
    target_time_indices = parse_time_indices(args.target_time_indices)

    config_path = run_dir / "config_train.yaml"
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"Use an empty --outdir: {run_dir}")
    for label in ("best", "latest"):
        target = checkpoint_dir / f"{label}_dmpigcn.pth"
        if target.exists():
            raise FileExistsError(f"Choose another --checkpoint-dir: {target}")

    config = build_config(
        load_yaml(base_config),
        data_root=data_root,
        output_dir=run_dir,
        device=args.device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        target_time_indices=target_time_indices,
    )
    if not args.dry_run:
        run_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ddpm_checkpoint, run_dir / "ddpm_best.pt")
        save_yaml(config, config_path)
    print(f"[Config] {config_path}")
    print(f"[Data] {data_root}")
    print("[Mode] current-frame DM-PIGCN reconstruction")
    print("[Mode] history_steps_k=0, include_target_sparse_observations=true")
    print(f"[Mode] target_time_indices={target_time_indices}")
    print(f"[Resource] device={args.device} | batch_size={args.batch_size} | epochs={args.epochs}")

    run_checked(
        [sys.executable, "-u", "main.py", "--config", str(config_path)],
        cwd=repo_dir,
        dry_run=args.dry_run,
        progress_every=args.progress_every,
        run_dir=run_dir,
        epochs=args.epochs,
        target_time_indices=target_time_indices,
    )
    if not args.dry_run:
        export_outputs(run_dir, checkpoint_dir)


if __name__ == "__main__":
    main()
