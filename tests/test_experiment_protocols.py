import csv
import sys
from dataclasses import replace

import h5py
import numpy as np
import pytest
import torch

from datasets.gas import build_loaders
from datasets.splits import read_partition
from evaluation import eval_learned_sparse_mean_std as evaluation
from evaluation.analyze_paired_performance import load_run, same_protocol
from evaluation.receipts import matches_evaluation
from experiments.ablations import run_ablations as combo
from models.lno_fusion import WindAwareGCN
from train import AmpHelper, PhysicsLoss, build_model, evaluate


def test_downwind_message_and_isolated_node():
    graph = WindAwareGCN(1, 1, sigma=1)
    graph.linear1.weight.data.fill_(1)
    graph.linear2.weight.data.fill_(1)
    features = torch.ones(1, 3, 1)
    pos = torch.tensor([[[0., 0.], [1., 0.], [0., 0.]]], requires_grad=True)
    wind = torch.tensor([[[1., 0.]]]).expand_as(pos)
    out = graph(features, pos, wind, torch.tensor([[True, True, False]]))
    assert out[0, 0] == 1 and out[0, 1] > 1 and out[0, 2] == 0
    out.sum().backward()
    assert torch.isfinite(pos.grad).all()


def test_fixed_diffusivity_and_mask():
    loss = PhysicsLoss(dx=1, dy=1, dt=2, D=0.1)
    assert not list(loss.parameters())
    wind = torch.zeros(2, 3)
    values = torch.arange(3.).view(1, 3, 1, 1, 1).expand(2, 3, 1, 8, 8)
    mask = torch.zeros(2, 1, 8, 8)
    assert loss(values, wind, wind, mask).item() == pytest.approx(0.25)
    assert loss(values, wind, wind, torch.ones_like(values)) == 0
    assert loss(torch.ones_like(values), wind, wind, mask) == 0
    with pytest.raises(ValueError):
        PhysicsLoss(dt=0)


def test_single_ablation_switches(monkeypatch, tmp_path):
    baseline = combo.AblationSpec("full", "LIFT")
    for spec, change in zip(combo.EXISTING_ABLATIONS, (
        {"pde_weight": 0.0}, {"diff_weight": 0.0}, {"use_gcn": False},
    ), strict=True):
        assert replace(spec, name="full", title="LIFT", train=True) == replace(baseline, **change)
    calls = []
    monkeypatch.setattr(combo, "call", lambda command, *_: (0, calls.append(command)))
    monkeypatch.setattr(sys, "argv", ["ablations", "--dry-run", "--train-components",
                                     "--no-train-new", "--outdir", str(tmp_path / "runs")])
    combo.main()
    assert len(calls) == 6
    for spec, train, test in zip(combo.EXISTING_ABLATIONS, calls[::2], calls[1::2], strict=True):
        assert ("--no-diffusion-prior" in train) == (spec.diff_weight == 0)
        for flag, expected in (("pde-weight", spec.pde_weight), ("diff-weight", spec.diff_weight)):
            assert float(train[train.index("--" + flag) + 1]) == expected
            assert float(test[test.index("--expect-" + flag) + 1]) == expected
        for command in (train, test):
            assert ("--no-use-gcn" in command) == (not spec.use_gcn)
    assert not (tmp_path / "runs").exists()


def test_window_evaluation_matches_validation(tmp_path, monkeypatch):
    monkeypatch.setenv("LIFT_SPLIT_POLICY", "temporal")
    path = tmp_path / "windows.h5"
    with h5py.File(path, "w") as source:
        for i in range(29):
            group = source.create_group(f"Sample_{i}")
            group.attrs.update(frame_start=i, frame_end=i + 1)
            group["full_concentration"] = np.full((2, 16, 16), i / 30, dtype=np.float32)
            group["sparse_coords"] = np.array([[1, 2]])
            group["sparse_values"] = np.full((2, 1, 1), i / 30)
            group["wind_u"] = group["wind_v"] = np.zeros(2)
            group["source_mask"] = np.zeros((16, 16))
    cpu = torch.device("cpu")
    arch = {"embed_dim": 8, "depth": 2}
    model = build_model("resnet", 4, 1, 16, arch, cpu)
    ckpt = tmp_path / "model.pth"
    torch.save({"state_dict": model.state_dict(), "algo": "resnet", "arch": arch,
                "data_partition": read_partition(path)}, ckpt)
    args = ["evaluate", "--preset", "resnet", "--device", "cpu", "--grid-size", "16",
            "--seq-len", "2", "--data-root", str(path), "--checkpoint", str(ckpt),
            "--batch-size", "2"]
    for cap, complete in [(1, "no"), (0, "yes")]:
        out = tmp_path / f"evaluation_{cap}"
        monkeypatch.setattr(sys, "argv", args + ["--max-samples", str(cap), "--outdir", str(out)])
        evaluation.main()
        with (out / "summary_mean_std.csv").open(encoding="utf-8") as stream:
            summary = next(csv.DictReader(stream))
        assert summary["sample_count_ok"] == complete
        assert summary["expected_samples"] == "2"
        assert matches_evaluation(out / "summary_mean_std.csv", path, ckpt, split="test") == (cap == 0)
    assert not matches_evaluation(out / "summary_mean_std.csv", path, ckpt, split="val")
    with pytest.raises(FileExistsError):
        evaluation.main()
    info, pairs = load_run("resnet", out)
    assert set(pairs) == {("Sample_27", 0), ("Sample_28", 0)}
    with pytest.raises(ValueError, match="membership_sha256"):
        same_protocol(info, dict(info, membership_sha256="other"), "other")
    with (out / "per_sample_metrics.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["record"] for row in rows] == ["Sample_27", "Sample_28"]
    assert float(summary["RMSE_std"]) == pytest.approx(np.std([float(r["RMSE"]) for r in rows], ddof=1))
    for size in (1, 2):
        _, _, loader = build_loaders(size, 0, 16, data_root=str(path), num_workers=0, seq_len=2)
        metrics = evaluate(model, loader, cpu, AmpHelper(False))
        for metric, index in (("RMSE", 1), ("MAE", 4), ("GradRMSE", 2), ("SSIM", 3)):
            assert metrics[index] == pytest.approx(float(summary[metric + "_mean"]), abs=1e-5)
    monkeypatch.setenv("LIFT_SPLIT_POLICY", "records")
    assert not matches_evaluation(out / "summary_mean_std.csv", path, ckpt, split="test")


def test_dm_plot_scans_only_the_requested_holdout():
    from visualization.viz_comparison import iter_dmpigcn_graph_samples

    bundle = {part: {"graph_samples": [part]} for part in ("train", "valid", "test")}
    assert iter_dmpigcn_graph_samples(bundle, "test") == ["test"]
    for split in ("train", "all"):
        with pytest.raises(ValueError):
            iter_dmpigcn_graph_samples(bundle, split)


def test_driver_reports_failure_after_remaining_tasks(monkeypatch, tmp_path):
    from experiments.simulation import run_lift as driver

    seen = []

    def fake_task(**kwargs):
        seen.append(kwargs["ratio_label"])
        if len(seen) == 1:
            raise ValueError("Invalid input")
        return True

    monkeypatch.setattr(driver, "prepare_diffusion_prior", lambda *_: None)
    monkeypatch.setattr(driver, "run_one", fake_task)
    monkeypatch.setattr(sys, "argv", ["driver", "--ratios", "1pct", "2pct",
                                     "--outdir", str(tmp_path), "--viz-outdir", str(tmp_path)])
    with pytest.raises(SystemExit, match="Failed ratios: 1pct"):
        driver.main()
    assert seen == ["1pct", "2pct"]
