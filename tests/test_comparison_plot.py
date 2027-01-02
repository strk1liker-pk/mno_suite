import csv
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from visualization import viz_comparison as viz
from visualization import viz_real_sensor_holdout as real


def test_comparison_uses_only_requested_files_and_checks_partition(tmp_path, monkeypatch):
    from datasets.gas import GasDataset
    from examples.synthetic_demo import write_examples
    from train import build_model

    monkeypatch.setenv("LIFT_SPLIT_POLICY", "temporal")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    data = tmp_path / "my data.hdf5"
    write_examples(data, 32)
    dataset = GasDataset(which="test", s=32, data_root=data, return_sequence=True, seq_len=8)
    partition = dataset.data_partition
    dataset.reader.close()
    arch = {"embed_dim": 8, "depth": 2, "obs_val_in_dim": 3}
    model = build_model("resnet", 4, 1, 32, arch, torch.device("cpu"))
    checkpoint = tmp_path / "my model.pt"
    blob = dict(algo="resnet", grid_size=32, arch=arch, state_dict=model.state_dict(),
                data_partition=partition, protocol={"c_activation": "identity"})
    torch.save(blob, checkpoint)
    output = tmp_path / "plots"
    argv = ["comparison", "--data-root", str(data), "--outdir", str(output), "--grid-size", "32",
            "--output-scale", "1", "--all-in-one-panel-size", "48", "--resnet-ckpt", str(checkpoint)]
    monkeypatch.setattr("sys.argv", argv)
    viz.main()
    images = list(output.rglob("*.png"))
    assert len(images) == 1
    before = images[0].read_bytes()
    with pytest.raises(FileExistsError):
        viz.main()
    assert images[0].read_bytes() == before
    monkeypatch.setattr("sys.argv", argv[:-1] + [str(tmp_path / "missing.pt")])
    with pytest.raises(FileNotFoundError, match="missing.pt"):
        viz.main()
    monkeypatch.setattr("sys.argv", argv + ["--c-activation", "sigmoid"])
    with pytest.raises(ValueError, match="c_activation"):
        viz.main()
    monkeypatch.setattr("sys.argv", argv)
    torch.save(dict(blob, data_partition={}), checkpoint)
    with pytest.raises(ValueError, match="partition"):
        viz.main()


def test_explicit_record_and_opt_in_frame_summary(tmp_path, monkeypatch):
    from examples.synthetic_demo import write_examples
    from visualization import viz_reference_sequence as evolution
    from visualization import viz_sparse_ratio_datasets as layouts

    data = tmp_path / "user-field.h5"
    write_examples(data, 32)
    with pytest.raises(KeyError, match="543"):
        layouts.load_sample(data, 543)
    output = tmp_path / "figures"
    args = ["evolution", "--data-root", str(data), "--sample-id", "2", "--frame-indices", "0,7",
            "--outdir", str(output), "--dpi", "40", "--output-format", "png"]
    monkeypatch.setattr("sys.argv", args)
    evolution.main()
    assert (output / "ground_truth_evolution.png").exists()
    assert not list(output.glob("*.csv"))
    monkeypatch.setattr("sys.argv", args + ["--audit-csv", "--filename", "selected"])
    evolution.main()
    with (output / "selected_frames.csv").open(encoding="utf-8") as stream:
        assert [int(row["frame_index"]) for row in csv.DictReader(stream)] == [0, 7]
    monkeypatch.setattr("sys.argv", ["layouts", "--data-root", str(data), "--ratios", "1pct", "2pct"])
    with pytest.raises(SystemExit) as exc:
        layouts.main()
    assert exc.value.code == 2


def test_comparison_renders_unmodified_predictions_and_absolute_errors(tmp_path):
    gt = np.linspace(0, 1, 16).reshape(1, 4, 4)
    predictions = {"ours": gt[:, ::-1].copy(), "lmo": np.full_like(gt, 0.25)}
    original = {key: value.copy() for key, value in predictions.items()}
    output = tmp_path / "comparison.png"
    with patch.object(viz, "field_to_rgb_scheme", wraps=viz.field_to_rgb_scheme) as render:
        viz.plot_all_models_temporal_png(
            gt, predictions, np.zeros((1, 2)), np.zeros((1, 1)), np.ones(1, dtype=bool),
            [0], output, None, "nearest", 48, 2, False, 1, 1.0, next(iter(viz.COLOR_SCHEMES)),
        )
    assert output.read_bytes().startswith(b"\x89PNG")
    reference, first, first_error, second, second_error = render.call_args_list
    np.testing.assert_array_equal(reference.args[0], gt[0])
    for key, panel, error in [("ours", first, first_error), ("lmo", second, second_error)]:
        np.testing.assert_array_equal(panel.args[0], original[key][0])
        np.testing.assert_array_equal(error.args[0], np.abs(original[key][0] - gt[0]))
        assert panel.args[1] == reference.args[1]
        assert error.args[1] == first_error.args[1]


def test_aligned_curves_use_release_and_time_instead_of_lowest_error(tmp_path):
    def predictions(observed_count, **kwargs):
        keys = [("r1", 0), ("r1", 8)]
        if observed_count != 8:
            keys.reverse()
        true = torch.arange(2 * 8 * 9).reshape(2, 8, 9).float() / 150
        pred = true.clone()
        pred[keys.index(("r1", 0))] += 0.2
        mask = torch.zeros_like(true)
        mask[:, :, observed_count:] = 1
        return dict(
            true=true, pred=pred, mask=mask, dataset=SimpleNamespace(index=keys),
            checkpoint_path="test", checkpoint_args={}, test_experiments=["r1"],
            hidden_indices=list(range(observed_count, 9)), visible_indices=list(range(observed_count)),
        )

    with patch.object(real, "load_model_predictions", side_effect=predictions), \
            patch("matplotlib.figure.Figure.savefig"):
        real.plot_holdout_configuration_comparison(
            None, None, tmp_path, "lstm", [8, 5, 3], 42, 0, "cpu", sample_alignment="aligned"
        )
    audit = tmp_path / "holdout_combinations_lstm_curve_selection.csv"
    with audit.open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1 + 4 + 6
    assert {(row["experiment"], row["window_start"]) for row in rows} == {("r1", "0")}
    np.testing.assert_allclose([float(row["rmse"]) for row in rows], 0.2, atol=1e-6)
