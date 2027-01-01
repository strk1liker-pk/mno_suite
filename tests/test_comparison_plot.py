import csv
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from visualization import viz_final_comparison_1pct as viz
from visualization import viz_real_sensor_holdout as real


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
