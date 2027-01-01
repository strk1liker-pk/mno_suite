"""Exercise sparse reconstruction with temporary, synthetic HDF5 records."""

import argparse
import math
import tempfile
from pathlib import Path

import h5py
import numpy as np
import torch

from datasets.gas import GasDataset, collate_gas
from models.lno_fusion import WindAwareGCN
from train import (
    PhysicsLoss, build_model, evaluation_concentration, forward_model,
    prepare_temporal_inputs, sample_metrics, source_loss,
)


def write_examples(path, size):
    y, x = np.mgrid[:size, :size]
    sensors = np.random.default_rng(42).choice(size**2, round(size**2 * 0.01), replace=False)
    rows, cols = np.unravel_index(sensors, (size, size))
    source = np.zeros((size, size), np.float32)
    source[size // 2, size // 4] = 1
    with h5py.File(path, "x") as file:
        for k in range(10):
            t = np.arange(8)[:, None, None] + 8 * k
            radius2 = (x / size - 0.25 - 0.006 * t)**2 + (y / size - 0.5)**2
            field = np.exp(-radius2 / 0.025).astype(np.float32)
            group = file.create_group(f"Sample_{k:05d}")
            group.attrs.update(frame_start=k * 8, frame_end=k * 8 + 7)
            group["full_concentration"] = field
            group["sparse_coords"] = np.column_stack((cols, rows))
            group["sparse_values"] = field[:, rows, cols, None]
            group["wind_u"] = np.full(8, 0.006 * size, np.float32)
            group["wind_v"] = np.zeros(8, np.float32)
            group["source_mask"] = source


def synthetic_batch(size):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "synthetic.h5"
        write_examples(path, size)
        data = GasDataset(which="training", s=size, data_root=path, return_sequence=True,
                          seq_len=8, split_policy="temporal")
        try:
            return collate_gas([data[0]])
        finally:
            data.reader.close()


def check_gradients(model, loss):
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
    if norm.item() == 0:
        raise RuntimeError("No gradient reached the model")


def run(device_name="cpu"):
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("LIFT requires a CUDA-enabled PyTorch installation and a visible GPU")
    torch.manual_seed(42)
    if device.type == "cpu":
        size = 32
        batch = synthetic_batch(size)
        _, pos, values, mask, _, u, v, _ = prepare_temporal_inputs(batch, device)
        wind = torch.stack((u[:, 0], v[:, 0]), dim=-1)[:, None].expand_as(pos)
        graph = WindAwareGCN(3, 3)
        nodes = graph(values[:, 0], pos, wind, mask.bool())
        check_gradients(graph, nodes.square().mean())
        model = build_model("resnet", 4, 1, size, {"embed_dim": 8, "depth": 2}, device)
    else:
        size = 128
        model = build_model("mambano", 4, 1, size, {"obs_val_in_dim": 3}, device)
        batch = synthetic_batch(size)

    pred, src, logit, target, _, u, v, source = forward_model(model, batch, device)
    if pred.shape != target.shape or pred.shape != (1, 8, 1, size, size):
        raise RuntimeError(f"Unexpected output shape: {pred.shape}")
    residual = PhysicsLoss(dx=1, dy=1, dt=1, D=0.1).to(device)
    loss = (pred - target).square().mean() + 0.04 * residual(pred, u, v, source)
    if device.type == "cuda":
        loss = loss + 0.05 * source_loss(src, logit, source, sigma=3.0)
    check_gradients(model, loss)
    metrics = sample_metrics(evaluation_concentration(pred.detach(), "identity"), target, 0.005, 0.02)
    if not all(math.isfinite(metrics[name]) for name in ("RMSE", "MAE", "GradRMSE", "SSIM")):
        raise FloatingPointError("Nonfinite reconstruction metrics")
    return tuple(pred.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    shape = run(args.device)
    name = "WindAwareGCN and ResNet" if args.device == "cpu" else "LIFT"
    print(f"Synthetic demo OK: {name}, output {shape}, losses, gradients and metrics checked.")
