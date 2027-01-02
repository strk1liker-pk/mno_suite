"""Exercise experiment planning and failure paths without starting training."""

import csv
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from experiments.ablations import run_ablations as combo
from experiments.ablations import run_lift_sensitivity_experiments as sensitivity
from experiments.baselines import run_baselines as core
from experiments.baselines import run_extended_baselines as baselines


def option(command, name):
    return command[command.index(name) + 1]


def test_core_paths_and_validation_metric(monkeypatch):
    commands = []
    monkeypatch.setattr(baselines, "execute", lambda cmd, dry: commands.append(cmd))
    monkeypatch.setattr(sys, "argv", [
        "core", "--dry-run", "--ratios", "0.5pct", "2pct",
        "--data-dir", "fields", "--data-template", "my {ratio}_{grid_size}.h5",
        "--grid-size", "64", "--trainable-baselines", "lmo", "--best-metric", "active_rmse",
    ])
    core.main()
    assert [Path(option(cmd, "--data-root")) for cmd in commands] == [
        Path("fields/my 0p5pct_64.h5"), Path("fields/my 2pct_64.h5")
    ]
    for cmd in commands:
        assert option(cmd, "--best-metric") == "active_rmse"
        assert option(cmd, "--grad-accum-steps") == "1"
        assert "--resume" not in cmd


@pytest.mark.parametrize("driver", [core, baselines, combo])
def test_single_file_cannot_supply_multiple_ratios(monkeypatch, driver):
    monkeypatch.setattr(sys, "argv", [
        "driver", "--dry-run", "--ratios", "1pct", "2pct", "--data-root", "my.h5",
    ])
    with pytest.raises((ValueError, SystemExit)):
        driver.main()


def test_file_propagated_to_training_and_both_interpolation_splits(monkeypatch):
    commands = []
    monkeypatch.setattr(baselines, "execute", lambda cmd, dry: commands.append(cmd))
    monkeypatch.setattr(sys, "argv", [
        "extended", "--dry-run", "--data-root", "my data.h5", "--trainable-baselines", "resnet",
    ])
    baselines.main()
    train, validation, test = commands
    assert [option(cmd, "--data-root") for cmd in commands] == ["my data.h5"] * 3
    assert option(train, "--algo") == "resnet"
    assert [option(cmd, "--split") for cmd in (validation, test)] == ["val", "test"]


def test_no_silent_resume_or_batch_retries(monkeypatch, tmp_path):
    inputs = tmp_path / "input.h5"
    inputs.touch()
    root = tmp_path / "runs"
    old = root / "1pct" / "lmo"
    old.mkdir(parents=True)
    (old / "DONE").touch()
    commands = []

    def fail(command, *, check):
        assert check
        commands.append(command)
        raise subprocess.CalledProcessError(1, command, stderr="CUDA out of memory")

    monkeypatch.setattr(baselines.subprocess, "run", fail)
    monkeypatch.setattr(sys, "argv", [
        "core", "--data-root", str(inputs), "--outdir", str(root),
        "--trainable-baselines", "lmo", "pinn", "lstm",
    ])
    with pytest.raises(SystemExit, match="1pct/lmo"):
        core.main()
    assert [option(cmd, "--algo") for cmd in commands] == ["pinn", "lstm"]
    assert [option(cmd, "--batch-size") for cmd in commands] == ["16", "64"]
    assert (old / "DONE").exists()
    assert not list(root.glob("*.csv"))


def test_multi_ratio_no_priors(monkeypatch):
    calls = []
    monkeypatch.setattr(combo, "call", lambda command, dry: (0, calls.append(command)))
    monkeypatch.setattr(sys, "argv", [
        "ablation", "--only", "no_physics_no_diffusion", "--dry-run",
        "--ratios", "0.5pct", "2pct", "--data-template", "fields_{label}.h5", "--grid-size", "64",
    ])
    combo.main()
    assert len(calls) == 4
    for label, train, evaluate in zip(["0.5pct", "2pct"], calls[::2], calls[1::2], strict=True):
        assert "--no-diffusion-prior" in train and "--diffusion-checkpoint" not in train
        assert option(evaluate, "--ratio") == label
        for cmd in (train, evaluate):
            assert Path(option(cmd, "--data-root")) == Path("data") / f"fields_{label}.h5"
            assert option(cmd, "--grid-size") == "64"
            assert "--resume" not in cmd


def test_resume_targets_same_checkpoint_when_selecting_one_ratio(monkeypatch):
    calls = []
    monkeypatch.setattr(combo, "call", lambda command, dry: (0, calls.append(command)))
    base = ["ablation", "--only", "ablation_no_diff", "--dry-run"]
    monkeypatch.setattr(sys, "argv", base + ["--ratios", "1pct", "2pct"])
    combo.main()
    assert len(calls) == 4
    initial, first_eval = calls[:2]
    monkeypatch.setattr(sys, "argv", base + ["--ratios", "1pct", "--resume"])
    combo.main()
    resumed, second_eval = calls[4:]
    assert "--resume" not in initial
    assert option(first_eval, "--checkpoint") == option(second_eval, "--checkpoint")
    assert Path(option(resumed, "--resume")) == (
        Path(option(initial, "--checkpoint-dir")) / f"latest_{option(initial, '--run-name')}.pth"
    )
    monkeypatch.setattr(sys, "argv", base + ["--eval-only"])
    combo.main()
    assert calls[6:] == [first_eval]


def test_prior_and_model_use_same_data_and_window(monkeypatch):
    commands = []
    monkeypatch.setattr(sensitivity, "execute", lambda cmd, dry: commands.append(cmd))
    monkeypatch.setattr(sys, "argv", [
        "sensitivity", "--dry-run", "--stages", "prior-quality", "--prior-epochs", "10",
        "--data-root", "example.h5", "--seq-len", "4", "--stride", "2", "--grid-size", "64",
    ])
    sensitivity.main()
    prior, train, evaluate = commands
    for cmd in commands:
        assert option(cmd, "--data-root") == "example.h5"
        assert option(cmd, "--stride") == "2"
        assert option(cmd, "--grid-size") == "64"
    assert option(prior, "--seq_len") == option(train, "--seq_len") == option(evaluate, "--seq-len") == "4"
    assert Path(option(train, "--diffusion-checkpoint")).parent == Path(option(prior, "--outdir"))


def test_prior_snapshot_must_match_partition_and_epoch(monkeypatch, tmp_path):
    args = SimpleNamespace(prior_snapshots=tmp_path, prior_outdir=tmp_path, prior_epochs="10",
                           dry_run=False, data_root=tmp_path / "input.h5", grid_size=64, seq_len=4)
    partition = {"policy": "temporal", "membership_sha256": "first"}
    monkeypatch.setattr(sensitivity, "read_partition", lambda _: partition)
    snapshot = tmp_path / "diffusion_prior_epoch_010.pth"
    payload = {"data_partition": dict(partition, membership_sha256="other"),
               "grid_size": 64, "seq_len": 4, "epoch": 10, "state_dict": {"x": torch.ones(1)}}
    torch.save(payload, snapshot)
    with pytest.raises(ValueError, match="partition"):
        sensitivity.prepare_prior(args)
    torch.save(dict(payload, data_partition=partition, epoch=9), snapshot)
    with pytest.raises(ValueError, match="epoch"):
        sensitivity.prepare_prior(args)


@pytest.mark.parametrize("families", [["pde"], ["pde", "diffusion"]])
def test_sensitivity_only_reports_requested_families(tmp_path, families):
    args = SimpleNamespace(dry_run=False, outdir=tmp_path, weight_families=families)
    exp = sensitivity.Experiment("weight_pde", "pde_1x", 42, 0.04, 0.02, None, multiplier=1)
    summary = tmp_path / exp.family / exp.run_id / "mean_std" / "summary_mean_std.csv"
    summary.parent.mkdir(parents=True)
    row = {f"{metric}_{stat}": 1 for metric in sensitivity.REPORT_METRICS for stat in ("mean", "std")}
    with summary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    sensitivity.summarize(args, [exp], {})
    with (tmp_path / "sensitivity_run_results.csv").open(encoding="utf-8", newline="") as stream:
        assert [entry["family"] for entry in csv.DictReader(stream)] == [f"weight_{family}" for family in families]
