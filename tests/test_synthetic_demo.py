from pathlib import Path

import pytest
import torch

from examples.synthetic_demo import run, synthetic_batch
from experiments.real_sensors import run_real_sensor_field_pipeline as real
from experiments.simulation import run_lift as simulation
from train import prepare_temporal_inputs


CONFIG = Path(__file__).resolve().parents[1] / "configs"


def test_cpu_demo():
    assert run("cpu") == (1, 8, 1, 32, 32)


def test_visualization_requires_complete_weights(tmp_path):
    from visualization.viz_baselines import load_state

    model = torch.nn.Linear(3, 1)
    path = tmp_path / "incomplete.pth"
    torch.save({"state_dict": {"module.weight": model.weight.detach()}}, path)
    with pytest.raises(RuntimeError, match="bias"):
        load_state(model, str(path), torch.device("cpu"))


def test_dense_targets_and_source_annotations_do_not_feed_the_network():
    batch = list(synthetic_batch(32))
    x, pos, values, mask, *_ = prepare_temporal_inputs(batch, "cpu")
    assert x[:, :, 0].sum().item() == 8 * 10
    assert not x[:, :, 1][x[:, :, 0] == 0].any()
    batch[0] = torch.ones_like(batch[0])
    batch[5] = torch.ones_like(batch[5])
    changed = prepare_temporal_inputs(batch, "cpu")
    for original, current in zip((x, pos, values, mask), changed):
        torch.testing.assert_close(original, current, rtol=0, atol=0)


def test_simulation_config():
    args = simulation.parse_args([f"@{CONFIG / 'lift_1pct.args'}", "--epochs", "2"])
    assert args.ratios == ["1pct"]
    assert args.seq_len == 8 and args.grid_size == 128
    assert args.pde_weight > 0 and args.diff_weight > 0
    command = simulation.build_base_cmd(args)
    assert command[command.index("--epochs") + 1] == "2"
    assert command[command.index("--algo") + 1] == "mambano"


def test_field_readout_config(tmp_path):
    args = real.parse_args([f"@{CONFIG / 'real_sensors.args'}",
                            "--layout", str(tmp_path / "layout.json"),
                            "--input", "responses.csv", "--outroot", str(tmp_path)])
    assert args.observed_counts == "8,5,3"
    assert args.seq_len == 8 and args.eval_stride == 8
    assert args.models.split(",") == ["lift", "lmo", "recfno", "resnet"]
