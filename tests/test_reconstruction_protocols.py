import csv
import json
from pathlib import Path
import math
import sys

import h5py
import numpy as np
import pytest
import torch

from datasets.preparation.generate_resolutions import create_dataset
from datasets.real_responses import check_cached_run, fit_response_scale, load_layout, normalize_responses, sensor_ids
from datasets.time_variant_gas import TimeVariantGasDataset
from evaluation import analyze_paired_performance as paired
from evaluation.eval_traditional_sparse_baselines import traditional_metrics
from evaluation.summarize_metrics import collect_learned
from experiments.real_sensors import train_real_sensor_holdout as temporal
from experiments.real_sensors.run_real_sensor_holdout_sweep import score_row
from tools import preprocess_sensors as prep
from train import compute_grad_rmse, compute_source_distance, sample_metrics, source_loss, source_metrics
from training.pde_loss import calculate_gas_pde_loss
from visualization.viz_comparison import color_from_scheme, parse_time_indices


EXAMPLE_LAYOUT = Path(__file__).resolve().parents[1] / "configs" / "sensor_layout_example.json"
SENSORS = sensor_ids(load_layout(EXAMPLE_LAYOUT, allow_example=True))


def test_example_is_not_a_real_layout(tmp_path):
    with pytest.raises(ValueError, match="interface tests"):
        load_layout(EXAMPLE_LAYOUT)
    duplicate = tmp_path / "layout.json"
    duplicate.write_text(json.dumps({"sensors": [{"id": "x", "xy": [0, 0]}] * 2}), encoding="utf-8")
    with pytest.raises(ValueError, match="unique"):
        load_layout(duplicate)

def test_target_changes_do_not_change_inputs(tmp_path):
    path = tmp_path / "probes.h5"
    with h5py.File(path, "w") as f:
        f["split"] = [b"train", b"val", b"test"]
        f["les_run_id"] = [b"a", b"b", b"c"]
        f["static_mean_fields"] = np.zeros((3, 3, 4, 4))
        f["probe_pos"] = [[-1, -1], [-1, -1], [1, 1]]
        f["dynamic_probes"] = np.ones((3, 1, 3, 3))
        f["dynamic_probes"][2, 0, 1, 0] = 3
    ds = TimeVariantGasDataset(path, "test", 1)
    before = ds[0]
    assert before[0][0].sum() == 2
    assert before[0][1, 0, 0] == 2
    with h5py.File(path, "r+") as f:
        f["static_mean_fields"][2, 0] = 42
        f["les_run_id"][2] = b"a"
    after = ds[0]
    assert not torch.equal(before[1], after[1])
    assert all(torch.equal(before[i], after[i]) for i in (0, 2, 3, 4, 5))
    with pytest.raises(ValueError, match="overlapping"):
        TimeVariantGasDataset(path, "test")


def test_response_scale_uses_only_training_releases():
    rows = [{f"gas_{sensor}_rel": value for sensor in SENSORS} for value in (-2., 1., 100.)]
    scale = fit_response_scale(rows[:2], SENSORS)
    normalize_responses(rows, scale, SENSORS)
    assert scale == 2 and rows[-1]["gas_a_norm"] == 50
    with pytest.raises(ValueError):
        fit_response_scale([{"gas_a_norm": 1.}], SENSORS)


def test_preprocessing_excludes_calibration_and_identifiers(tmp_path, monkeypatch):
    layout = load_layout(EXAMPLE_LAYOUT, allow_example=True)
    layout["wind_direction_deg"].update(scale=2, offset=1)
    rows = [dict(seconds=i, direction=i, speed=i,
                 **{sensor["column"]: i for sensor in layout["sensors"]}) for i in range(4)]
    monkeypatch.setattr(prep, "read_first_sheet", lambda _: (rows[0], rows))
    processed, summary = prep.preprocess_file(tmp_path / "release.xlsx", 2, layout)
    assert processed[0]["wind_direction_deg"] == 5
    assert len(processed) == 2
    assert processed[0]["gas_a_rel"] == 1.5
    assert not {"gas_a_norm", "gas_a_vdc", "source_file", "time_raw"}.intersection(processed[0])
    assert "source_file" not in summary


def test_preprocess_csv_command(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    layout = tmp_path / "layout.json"
    config = load_layout(EXAMPLE_LAYOUT, allow_example=True)
    config["example_only"] = False
    config["sensors"] = [{"id": f"s{i}", "xy": [i / 4, .3], "column": f"col{i}"} for i in range(4)]
    layout.write_text(json.dumps(config), encoding="utf-8")
    with (raw / "any_name.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["seconds", "direction", "speed", "col0", "col1", "col2", "col3"])
        writer.writerows([t, 45, 3, t, t, t, t] for t in range(6))
    out = tmp_path / "prepared"
    monkeypatch.setattr(sys, "argv", ["prepare", "--data-root", str(raw), "--layout", str(layout),
                                     "--baseline-rows", "2", "--outdir", str(out)])
    prep.main()
    with (out / "sensor_readings.csv").open(encoding="utf-8-sig") as stream:
        records = list(csv.DictReader(stream))
    assert len(records) == 4
    assert records[0]["experiment_id"] == "release_000001"
    assert float(records[0]["gas_s3_rel"]) == 1.5
    with pytest.raises(FileExistsError):
        prep.main()


def test_validation_sweep_never_constructs_test_windows(tmp_path, monkeypatch):
    layout = tmp_path / "layout.json"
    layout.write_text(json.dumps({"sensors": [{"id": s, "xy": [i / len(SENSORS), .5]}
                                               for i, s in enumerate(SENSORS)]}), encoding="utf-8")
    rows = [dict(experiment_id=f"e{i}", time_sec=t, wind_direction_deg=t, wind_speed=t,
                 **{f"gas_{ch}_rel": t + 1 for ch in SENSORS}) for i in range(3) for t in range(4)]
    # The test release has neither usable windows nor response values.
    rows.append({"experiment_id": "e3", "time_sec": 0})
    temporal.write_csv(tmp_path / "data.csv", rows)
    monkeypatch.setattr(sys, "argv", ["trainer", "--input", str(tmp_path / "data.csv"),
        "--layout", str(layout), "--observed-count", "2",
        "--outdir", str(tmp_path / "validation"), "--validation-only", "--model", "multiscale_bigru",
        "--epochs", "1", "--device", "cpu", "--seq-len", "4", "--hidden-dim", "8"])
    temporal.main()
    row = paired.read_one(next((tmp_path / "validation").glob("validation_*.csv")))
    assert not any(k.startswith("test_") for k in row)
    assert score_row(row) == float(row["val_rmse"])
    check_cached_run(row, row["input_sha256"], {"hidden_dim": 8})
    with pytest.raises(ValueError):
        check_cached_run(row, row["input_sha256"], {"hidden_dim": 16})
    with pytest.raises(ValueError):
        check_cached_run(row, "other input", {"hidden_dim": 8})
    with pytest.raises(ValueError):
        score_row({"test_rmse": 0.0})


def test_release_summary_weights_all_runs():
    from evaluation.summarize_real_sensor_holdout_runs import setting_means

    row = dict(model_label="temporal", observed_count=3, test_mae=.1, test_rmse=.4, test_pearson=.8)
    result = setting_means([row, dict(row, test_rmse=.2)])
    assert result[0]["runs"] == 2
    assert result[0]["test_rmse"] == pytest.approx(.3)
    with pytest.raises(ValueError, match="Mixed protocols"):
        setting_means([row, dict(row, input_sha256="other")])


def test_paired_analysis_counts_runs_not_layouts(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["paired", "--reference", "A", "--baseline", "B=B",
                                     "--outdir", str(tmp_path)])
    summary = dict.fromkeys(("ratio", "split", "samples", "grid_size", "data_root", "seq_len",
                             "stride", "split_policy", "membership_sha256", "statistical_unit"), "same")
    ref, base = {}, {}
    for i, (run, start, error) in enumerate([("a", 0, 2), ("a", 0, 2), ("a", 1, 4), ("b", 0, 7)]):
        ref[i] = dict(les_run_id=run, frame_start=start, RMSE=1.)
        base[i] = dict(ref[i], RMSE=error)
    monkeypatch.setattr(paired, "load_run", lambda name, _: (summary, ref if name == "LIFT" else base))
    paired.main()
    row = paired.read_one(tmp_path / "paired_significance.csv")
    assert (row["n_windows"], row["n_pairs"], row["unit"]) == ("4", "2", "les_run")
    assert float(row["baseline_mean"]) == 5.
    with pytest.raises(FileExistsError, match="already exist"):
        paired.main()
    base[0]["les_run_id"] = "c"
    with pytest.raises(ValueError, match="mismatch"):
        paired.main()
    for run in ("a", ""):
        for d in [ref, base]:
            for item in d.values():
                item["les_run_id"] = run
        dest = tmp_path / (run or "unknown")
        monkeypatch.setattr(sys, "argv", [*sys.argv[:-1], str(dest)])
        paired.main()
        row = paired.read_one(dest / "paired_significance.csv")
        for key in ("paired_t_p_holm", "wilcoxon_p_holm", "ci95_low", "ci95_high"):
            assert math.isnan(float(row[key]))


def test_grid_spacing_and_common_metrics():
    for n in [16, 32]:
        x = torch.linspace(0, 1, n).expand(2, n, n).contiguous()
        y = torch.full_like(x, .2)
        prediction, target = x[None, :, None], y[None, :, None]
        actual = traditional_metrics(x.numpy(), y.numpy(), .005, .02)
        assert actual == pytest.approx(sample_metrics(prediction, target, .005, .02))
        assert actual["GradRMSE_unit"] == pytest.approx(1.)
        assert actual["GradRMSE"] == pytest.approx(1 / (n - 1))
    with pytest.raises(ValueError):
        compute_grad_rmse(x, y, dx=0)


def test_masks_define_source_and_empty_masks_are_skipped():
    masks = torch.zeros(2, 1, 5, 5)
    masks[0, 0, 3, 2] = 1.
    logits = torch.zeros_like(masks)
    logits[0, 0, 3, 1] = 1.
    assert compute_source_distance(logits, masks) == 1.
    assert math.isnan(compute_source_distance(logits, masks * 0))
    assert source_metrics(logits, True, masks, 1.)[1] == [1.]
    logits.requires_grad_()
    source_loss(logits[:, None], True, masks, 1.).backward()
    assert logits.grad[0, 0, 3, 2] < 0
    assert logits.grad[1].count_nonzero() == 0


def test_anisotropic_diffusion():
    pulse = torch.zeros(1, 1, 5, 5)
    pulse[0, 0, 2, 2] = 1.
    wind = torch.zeros(1, 4, 5, 5)
    value = calculate_gas_pde_loss(pulse, [wind], dx=2., dy=1., D_eff=1.)
    assert value.item() == pytest.approx(4 * (1 / 4 + 1) / 25)


def test_resolution_transfer_distinguishes_repeated_frame_numbers(tmp_path):
    src, dst = tmp_path / "src.h5", tmp_path / "dst.h5"
    with h5py.File(src, "w") as f:
        for i in [0, 1]:
            g = f.create_group(f"Sample_{i}")
            g.attrs.update(frame_start=0, frame_end=1, les_run_id=str(i))
            g["full_concentration"] = np.full((2, 8, 8), i)
            g["source_mask"] = np.full((8, 8), i)
            g["wind_u"] = g["wind_v"] = np.zeros(2)
            g["sparse_values"] = np.full((2, 1, 1), i)
            g["sparse_coords"] = np.array([[1, 1]])
    create_dataset(src, dst, 4, "bilinear", None, 1, False)
    with h5py.File(dst) as f:
        for i in [0, 1]:
            for field in ["source_mask", "full_concentration"]:
                assert np.all(f[f"Sample_{i}/{field}"][:] == i)


def test_summary_and_rendering_filters(tmp_path):
    with (tmp_path / "summary_mean_std.csv").open("w", newline="") as stream:
        csv.writer(stream).writerows([
            ["split", "sample_count_ok", "load_mode", "split_policy"],
            ["val", "yes", "strict", "temporal"],
            ["test", "no", "strict", "temporal"],
            ["test", "yes", "partial", "temporal"],
            ["test", "yes", "strict", "records"],
            ["test", "yes", "strict", "temporal"],
        ])
    assert [row["split"] for row in collect_learned(tmp_path, "test")] == ["test"]
    assert parse_time_indices("uniform", 8) == [0, 4, 7]
    with pytest.raises(ValueError, match="Nonfinite"):
        color_from_scheme(math.nan, "viridis", "error")
