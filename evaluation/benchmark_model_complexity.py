from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn

from functools import partial

from datasets.splits import check_partition
from train import build_loaders, build_model, prepare_temporal_inputs


DEFAULT_DMPIGCN_REPO = "third_party/GasLeakagePIGCN_repo"
DEFAULT_DMPIGCN_CONFIG = f"{DEFAULT_DMPIGCN_REPO}/config_train.yaml"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    algo: str
    checkpoint: str
    fallback_arch: dict[str, Any]


def standard_specs(args: argparse.Namespace) -> list[ModelSpec]:
    specs = [
        ModelSpec("LIFT", "mambano", "",
                  {"embed_dim": 32, "depth": 8, "mambano_backbone": "modified"}),
        ModelSpec("LMO", "lmo", "",
                  {"embed_dim": 32, "depth": 8}),
        ModelSpec("PINN", "pinn", "",
                  {"embed_dim": 32, "depth": 8}),
        ModelSpec("RecFNO", "recfno", "",
                  {"embed_dim": 32, "depth": 8}),
        ModelSpec("LSTM", "lstm", "",
                  {"embed_dim": 32, "depth": 8}),
        ModelSpec("PFs", "pfs", "",
                  {"embed_dim": 64, "depth": 8}),
        ModelSpec("FNO", "fno", "",
                  {"embed_dim": 64, "width": 64, "depth": 6, "modes1": 16, "modes2": 16}),
        ModelSpec("CNO", "cno", "",
                  {"embed_dim": 32, "depth": 3}),
        ModelSpec("DeepONet", "deeponet", "",
                  {"embed_dim": 128, "depth": 8}),
        ModelSpec("ResNet", "resnet", "",
                  {"embed_dim": 64, "depth": 10}),
        ModelSpec("U-Net", "unet", "",
                  {"embed_dim": 48, "depth": 8}),
    ]
    names = {s.name.lower(): s for s in specs}
    selected = {}
    for entry in args.checkpoint:
        name, sep, path = entry.partition("=")
        key = name.lower()
        if not sep or not path or key not in names or key in selected:
            raise ValueError(f"Use distinct MODEL=PATH entries for {', '.join(names)}")
        spec = names[key]
        selected[key] = ModelSpec(spec.name, spec.algo, path, spec.fallback_arch)
    return list(selected.values())


def clean_state_dict(value: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {key.removeprefix("module."): tensor for key, tensor in value.items()}


def load_checkpoint(path: Path) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    blob = torch.load(str(path), map_location="cpu")
    if not isinstance(blob, dict):
        raise TypeError(f"Unsupported checkpoint payload: {type(blob).__name__}")
    state = blob.get("state_dict", blob.get("model_state_dict", blob))
    if not isinstance(state, dict):
        raise TypeError(f"Checkpoint has no state_dict: {path}")
    return clean_state_dict(state), dict(blob)


def load_model(spec: ModelSpec, device: torch.device, grid_size: int, max_sensors: int, partition) -> nn.Module:
    state, metadata = load_checkpoint(Path(spec.checkpoint))
    check_partition(metadata, partition)
    aliases = {"lstm": "convlstm", "mno": "mambano"}
    saved = metadata.get("algo", spec.algo)
    if aliases.get(saved, saved) != aliases.get(spec.algo, spec.algo):
        raise ValueError(f"Expected {spec.algo}, found checkpoint for {saved}")
    if metadata.get("grid_size", grid_size) != grid_size:
        raise ValueError("Benchmark grid and checkpoint grid differ")
    arch = dict(spec.fallback_arch)
    if isinstance(metadata.get("arch"), dict):
        arch.update(metadata["arch"])
    arch.update({"obs_val_in_dim": 3, "max_sensors": max_sensors})
    model = build_model(spec.algo, 4, 1, grid_size, arch, device)
    result = model.load_state_dict(state, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(
            f"{spec.name} checkpoint mismatch: missing={result.missing_keys[:5]} "
            f"unexpected={result.unexpected_keys[:5]}"
        )
    return model.eval()


def prepare_inputs(batch: Any, device: torch.device) -> tuple[torch.Tensor, ...]:
    return prepare_temporal_inputs(batch, device)[:4]


def parameter_counts(model: nn.Module) -> tuple[int, int]:
    return sum(p.numel() for p in model.parameters()), sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure_latency(
    forward: Callable[[], Any], device: torch.device, warmup: int, repeats: int
) -> tuple[float, float, float]:
    with torch.no_grad():
        for _ in range(warmup):
            output = forward()
        del output
        synchronize(device)
        values: list[float] = []
        for index in range(repeats):
            start = time.perf_counter()
            output = forward()
            synchronize(device)
            values.append((time.perf_counter() - start) * 1000.0)
            del output
            if (index + 1) % max(1, repeats // 10) == 0:
                print(f"[Timing] {index + 1}/{repeats}", flush=True)
    return statistics.mean(values), statistics.stdev(values), float(np.percentile(values, 95))


def measure_memory(forward: Callable[[], Any], device: torch.device) -> tuple[float, float]:
    if device.type != "cuda":
        return float("nan"), float("nan")
    torch.cuda.empty_cache()
    synchronize(device)
    baseline = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        output = forward()
        synchronize(device)
    peak = torch.cuda.max_memory_allocated(device)
    del output
    return peak / 2**20, (peak - baseline) / 2**20


def profiler_flops(forward: Callable[[], Any], device: torch.device) -> tuple[int, list[str]]:
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.no_grad(), torch.profiler.profile(activities=activities, with_flops=True) as profile:
        output = forward()
        synchronize(device)
    del output
    events = profile.key_averages()
    total = int(sum(int(event.flops or 0) for event in events))
    unsupported = sorted(
        event.key for event in events
        if not event.flops and any(token in event.key.lower() for token in ("scan", "fft", "filtered", "scatter"))
    )
    return total, unsupported


def selective_scan_flops(model: nn.Module, steps: int) -> int:
    scan = getattr(model, "latent_mamba", None)
    if scan is None or not getattr(scan, "use_scan", False):
        return 0
    from MambaNOModule_gas import flops_selective_scan_ref

    length = int(scan.in_size) ** 2
    directions_times_channels = 4 * int(scan.d_inner)
    # The repository helper counts multiply-add as one MAC. Convert it to FLOPs.
    macs = flops_selective_scan_ref(
        B=1, L=length, D=directions_times_channels, N=int(scan.d_state),
        with_D=True, with_Z=False, with_Group=True,
    )
    return int(2 * macs * steps)


def lift_parameter_breakdown(model: nn.Module) -> dict[str, int]:
    groups = {"Encoder-Decoder": 0, "GCN and Node-to-Grid Fusion": 0, "2D State Space Scan": 0, "ConvGRU": 0}
    for name, parameter in model.named_parameters():
        if name.startswith(("obs_val_mlp", "gcn", "obs_proj", "beta_raw", "obs_alpha")):
            group = "GCN and Node-to-Grid Fusion"
        elif name.startswith("latent_mamba"):
            group = "2D State Space Scan"
        elif name.startswith("temporal_gru"):
            group = "ConvGRU"
        else:
            group = "Encoder-Decoder"
        groups[group] += parameter.numel()
    return groups


def lift_major_macs(
    model: nn.Module, forward: Callable[[], Any], inputs: tuple[torch.Tensor, ...]
) -> dict[str, int]:
    groups = {"Encoder-Decoder": 0, "GCN and Node-to-Grid Fusion": 0, "2D State Space Scan": 0, "ConvGRU": 0}
    handles = []

    def classify(name: str) -> str:
        if name.startswith(("obs_val_mlp", "gcn", "obs_proj")):
            return "GCN and Node-to-Grid Fusion"
        if name.startswith("latent_mamba"):
            return "2D State Space Scan"
        if name.startswith("temporal_gru"):
            return "ConvGRU"
        return "Encoder-Decoder"

    def hook(name: str, module: nn.Module, module_inputs: tuple[Any, ...], output: Any) -> None:
        tensor = output if torch.is_tensor(output) else None
        if tensor is None:
            return
        if isinstance(module, nn.Conv2d):
            macs = tensor.numel() * module.kernel_size[0] * module.kernel_size[1] * module.in_channels // module.groups
        elif isinstance(module, nn.ConvTranspose2d):
            source = module_inputs[0]
            macs = source.numel() * module.kernel_size[0] * module.kernel_size[1] * module.out_channels // module.groups
        elif isinstance(module, nn.Linear):
            macs = tensor.numel() * module.in_features
        else:
            return
        groups[classify(name)] += int(macs)

    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            handles.append(module.register_forward_hook(lambda m, x, y, n=name: hook(n, m, x, y)))
    with torch.no_grad():
        output = forward()
    del output
    for handle in handles:
        handle.remove()

    x_seq, _pos, _values, mask = inputs
    steps = x_seq.shape[1]
    sensors = int(mask[0].sum().item())
    channels = int(model.dims_encoder[-1])
    bottleneck_nodes = int(model.encoder_sizes[-1]) ** 2
    # Dense graph propagation and dense node-to-grid aggregation, excluding elementwise activations.
    groups["GCN and Node-to-Grid Fusion"] += int(
        steps * (sensors * sensors * channels + sensors * bottleneck_nodes * channels)
    )
    groups["2D State Space Scan"] += selective_scan_flops(model, steps) // 2
    return groups


def coverage_note(name: str, profiler_missing: list[str], manual_scan: int) -> tuple[str, str]:
    missing: list[str] = []
    status = "Profiler FLOPs"
    if name == "LIFT":
        status = "Profiler FLOPs + analytical selective-scan supplement"
        missing.extend([
            "alias-free filtered LReLU kernels",
            "graph cdist/top-k/softmax/normalization elementwise work",
        ])
        if manual_scan == 0:
            missing.append("selective_scan (supplement unavailable)")
    elif name == "LMO":
        status = "Lower bound"
        missing.extend(["LMO custom scan", "alias-free filtered LReLU kernels"])
    elif name == "CNO":
        status = "Lower bound"
        missing.append("alias-free filtered LReLU kernels")
    elif name in {"FNO", "RecFNO"}:
        status = "Lower bound"
        missing.append("FFT transforms when torch.profiler reports zero FLOPs")
    elif name == "DM-PIGCN":
        status = "Lower bound"
        missing.append("PyG scatter/message-passing kernels when profiler reports zero FLOPs")
    missing.extend(profiler_missing)
    return status, "; ".join(dict.fromkeys(missing)) or "None detected"


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, rows: list[dict[str, Any]]) -> None:
    """Summarize model size, operation counts and latency per input window."""
    lines = [
        "| Method | Params (M) | FLOPs (G) | Mean latency (ms) | P95 (ms) | Output fields | Coverage |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['method']} | {row['total_params_m']:.3f} | {row['forward_flops_g']:.3f} | "
            f"{row['latency_mean_ms']:.3f} +/- {row['latency_std_ms']:.3f} | "
            f"{row['latency_p95_ms']:.3f} | {row['output_fields']} | {row['flops_coverage']} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def benchmark_standard(
    args: argparse.Namespace, device: torch.device
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    _train, _val, test = build_loaders(
        batch_size=1, training_samples=args.training_samples, grid_size=args.grid_size,
        data_root=args.data_root, num_workers=args.num_workers, stride=1, seq_len=args.seq_len,
    )
    batch = next(iter(test))
    inputs = prepare_inputs(batch, device)
    max_sensors = int(inputs[3].shape[-1])
    results: list[dict[str, Any]] = []
    lift_rows: list[dict[str, Any]] = []
    failures: list[str] = []

    for spec in standard_specs(args):
        print(f"\n[Model] {spec.name} | checkpoint={spec.checkpoint}", flush=True)
        model = forward = None
        try:
            model = load_model(spec, device, args.grid_size, max_sensors, test.dataset.data_partition)
            forward = partial(model, *inputs)
            total_params, trainable_params = parameter_counts(model)
            mean_ms, std_ms, p95_ms = measure_latency(forward, device, args.warmup, args.repeats)
            peak_mb, incremental_mb = measure_memory(forward, device)
            measured_flops, missing_events = profiler_flops(forward, device)
            scan_extra = selective_scan_flops(model, args.seq_len) if spec.name == "LIFT" else 0
            coverage, uncovered = coverage_note(spec.name, missing_events, scan_extra)
            results.append({
                "method": spec.name,
                "input_output_scope": f"{args.seq_len}-frame input -> {args.seq_len} reconstructed fields",
                "output_fields": args.seq_len,
                "total_params_m": total_params / 1e6,
                "trainable_params_m": trainable_params / 1e6,
                "forward_flops_g": (measured_flops + scan_extra) / 1e9,
                "flops_per_output_field_g": (measured_flops + scan_extra) / args.seq_len / 1e9,
                "profiler_flops_g": measured_flops / 1e9,
                "manual_scan_flops_g": scan_extra / 1e9,
                "latency_mean_ms": mean_ms,
                "latency_std_ms": std_ms,
                "latency_p95_ms": p95_ms,
                "latency_per_output_field_ms": mean_ms / args.seq_len,
                "peak_inference_memory_mb": peak_mb,
                "incremental_forward_memory_mb": incremental_mb,
                "flops_coverage": coverage,
                "uncovered_custom_ops": uncovered,
                "checkpoint": spec.checkpoint,
            })
            print(
                f"[Result] params={total_params / 1e6:.3f}M flops={(measured_flops + scan_extra) / 1e9:.3f}G "
                f"latency={mean_ms:.3f}+/-{std_ms:.3f}ms p95={p95_ms:.3f}ms peak={peak_mb:.1f}MB",
                flush=True,
            )
            if spec.name == "LIFT":
                params = lift_parameter_breakdown(model)
                macs = lift_major_macs(model, forward, inputs)
                for name in params:
                    lift_rows.append({
                        "module": name,
                        "params_m": params[name] / 1e6,
                        "params_percent": 100.0 * params[name] / total_params,
                        "major_operator_macs_g": macs[name] / 1e9,
                        "major_operator_macs_percent": 100.0 * macs[name] / max(1, sum(macs.values())),
                        "coverage_note": "MAC estimates for convolution, linear layers, selective scan and dense fusion",
                    })
        except Exception as error:
            message = f"{spec.name}: {type(error).__name__}: {error}"
            failures.append(message)
            print(f"[MODEL FAIL] {message}", flush=True)
        finally:
            del forward, model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return results, lift_rows, failures


def benchmark_dmpigcn(args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    # Import through the already-tested isolation helpers used by final visualization.
    from visualization.viz_comparison import (
        align_pigcn_config_from_checkpoint,
        extract_dmpigcn_state_dict,
        isolated_dmpigcn_import,
        load_dmpigcn_checkpoint,
        move_graph_batch_to_device,
    )

    repo = Path(args.dmpigcn_repo).resolve()
    config = Path(args.dmpigcn_config).resolve()
    checkpoint = Path(args.dmpigcn_checkpoint).resolve()
    data = str(Path(args.data_root).resolve())
    with isolated_dmpigcn_import(repo):
        from main import Main

        runner = Main(str(config))
        runner.device = device
        runner.config.data["data_root"] = data
        runner.dataset_loader.data_cfg["data_root"] = data
        state = extract_dmpigcn_state_dict(checkpoint, device)
        align_pigcn_config_from_checkpoint(runner.config, state)
        objects = runner.build_system()
        model = objects["dm_pigcn_model"].to(device).eval()
        load_dmpigcn_checkpoint(model, checkpoint, device)
        sample = move_graph_batch_to_device(objects["dataset_bundle"][args.dmpigcn_split]["graph_samples"][0], device)
        forward = lambda: model.predict_field(sample) if hasattr(model, "predict_field") else model(sample)
        total_params, trainable_params = parameter_counts(model)
        mean_ms, std_ms, p95_ms = measure_latency(forward, device, args.warmup, args.repeats)
        peak_mb, incremental_mb = measure_memory(forward, device)
        measured_flops, missing_events = profiler_flops(forward, device)
        coverage, uncovered = coverage_note("DM-PIGCN", missing_events, 0)
        return {
            "method": "DM-PIGCN",
            "input_output_scope": "1 graph sample (history set by model configuration) -> 1 reconstructed target field",
            "output_fields": 1,
            "total_params_m": total_params / 1e6,
            "trainable_params_m": trainable_params / 1e6,
            "forward_flops_g": measured_flops / 1e9,
            "flops_per_output_field_g": measured_flops / 1e9,
            "profiler_flops_g": measured_flops / 1e9,
            "manual_scan_flops_g": 0.0,
            "latency_mean_ms": mean_ms,
            "latency_std_ms": std_ms,
            "latency_p95_ms": p95_ms,
            "latency_per_output_field_ms": mean_ms,
            "peak_inference_memory_mb": peak_mb,
            "incremental_forward_memory_mb": incremental_mb,
            "flops_coverage": coverage,
            "uncovered_custom_ops": uncovered,
            "checkpoint": str(checkpoint),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark complete reconstruction windows.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint", action="append", default=[], metavar="MODEL=PATH")
    parser.add_argument("--outdir", default="runs/benchmark")
    parser.add_argument("--grid-size", type=int, default=128)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--training-samples", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=500)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dmpigcn-repo", default=DEFAULT_DMPIGCN_REPO)
    parser.add_argument("--dmpigcn-config", default=DEFAULT_DMPIGCN_CONFIG)
    parser.add_argument("--dmpigcn-checkpoint")
    parser.add_argument("--dmpigcn-split", choices=("train", "valid", "test"), default="test")
    args = parser.parse_args()
    if not args.checkpoint and not args.dmpigcn_checkpoint:
        parser.error("Specify --checkpoint MODEL=PATH or --dmpigcn-checkpoint PATH")
    return args


def main() -> None:
    args = parse_args()
    if args.warmup < 1 or args.repeats < 2:
        raise ValueError("Use at least one warmup and two measured repetitions.")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; latency and memory must be measured on the target GPU.")
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    if any(outdir.iterdir()):
        raise FileExistsError(f"Choose an empty benchmark directory: {outdir}")
    print(
        f"[Config] device={device} precision=FP32 batch=1 T={args.seq_len} grid={args.grid_size} "
        f"warmup={args.warmup} repeats={args.repeats}", flush=True,
    )
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    rows, lift_rows, failures = benchmark_standard(args, device) if args.checkpoint else ([], [], [])
    if args.dmpigcn_checkpoint:
        print("\n[Model] DM-PIGCN (one complete h7 graph window -> one target field)", flush=True)
        try:
            rows.append(benchmark_dmpigcn(args, device))
        except Exception as error:
            failure = outdir / "dmpigcn_failure.txt"
            failure.write_text(f"{type(error).__name__}: {error}\n", encoding="utf-8")
            print(f"[DM-PIGCN FAIL] {error} | {failure}", flush=True)
            failures.append(f"DM-PIGCN: {type(error).__name__}: {error}")
    write_csv(outdir / "complexity_raw.csv", rows)
    write_csv(outdir / "lift_module_breakdown.csv", lift_rows)
    write_markdown(outdir / "complexity_table.md", rows)
    if failures:
        (outdir / "benchmark_failures.txt").write_text("\n".join(failures) + "\n", encoding="utf-8")
    environment = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": sys.version,
        "pytorch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "platform": platform.platform(),
        "precision": "FP32",
        "tf32_enabled": False,
        "batch_size": 1,
        "sequence_length": args.seq_len,
        "grid": [args.grid_size, args.grid_size],
        "warmup": args.warmup,
        "measured_repetitions": args.repeats,
        "timed_scope": "Model forward pass, from assembled inputs on the device to reconstructed fields",
        "flops_definition": "FLOPs; multiply and add are counted as two operations",
        "profiler_scope_note": (
            "The profiler counts supported convolution, linear and matrix multiplication operators. "
            "Counts are partial for activations, normalization, interpolation and the listed custom kernels."
        ),
        "lift_online_scope": "LIFT.forward reconstructs the field. The frozen denoiser supplies the training loss.",
    }
    (outdir / "benchmark_environment.json").write_text(
        json.dumps(environment, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if failures:
        raise SystemExit(f"{len(failures)} benchmark(s) failed; see {outdir / 'benchmark_failures.txt'}")
    print(f"[Done] {outdir / 'complexity_raw.csv'}", flush=True)


if __name__ == "__main__":
    main()
