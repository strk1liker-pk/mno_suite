from argparse import Namespace
from pathlib import Path

import h5py
import pytest

from datasets.gas import GasDataset
from datasets.paths import ratio_paths, sample_path
from evaluation.evaluate_manifest import main, read_manifest
from examples.synthetic_demo import write_examples


def test_exact_input_only(monkeypatch, tmp_path):
    existing = tmp_path / "some_other_name.h5"
    write_examples(existing, 32)
    monkeypatch.setenv("DATA_H5_HINT", str(existing))
    with pytest.raises(FileNotFoundError, match="missing.h5"):
        GasDataset(data_root=tmp_path / "missing.h5")
    with pytest.raises(ValueError, match="data-root"):
        GasDataset()
    with pytest.raises(ValueError, match="grid-size"):
        GasDataset(data_root=existing, s=64)
    with h5py.File(existing, "r+") as f:
        f["Sample_00000/sparse_coords"][0] = [-1, 1]
    with pytest.raises(ValueError, match="sparse_coords"):
        GasDataset(data_root=existing)


def test_ratio_paths(tmp_path):
    options = Namespace(data_dir=tmp_path, data_template="custom/{grid_size}_{label}.h5",
                        grid_size=16, data_root=None)
    paths = ratio_paths(options, ["0.5pct", "1pct"])
    assert paths["0.5pct"] == tmp_path / "custom/16_0.5pct.h5"
    assert sample_path(tmp_path, "0.5pct").name == "sample_0p5pct.h5"
    options.data_root = Path("shared.h5")
    with pytest.raises(ValueError, match="distinct"):
        ratio_paths(options, ["1pct", "2pct"])
    with pytest.raises(ValueError, match="label"):
        ratio_paths(options, ["../outside"])


def test_manifest_uses_explicit_paths_and_reports_missing_files(tmp_path, capsys):
    manifest = tmp_path / "selection.csv"
    manifest.write_text("ratio,model,checkpoint\n1pct,lift,model.pth\n", encoding="utf-8")
    assert read_manifest(manifest)[0]["checkpoint"] == tmp_path / "model.pth"
    output = tmp_path / "evaluations"
    args = ["--manifest", str(manifest), "--data-root", "measurements.h5", "--outdir", str(output)]
    main([*args, "--dry-run"])
    assert "measurements.h5" in capsys.readouterr().out
    assert not output.exists()
    with pytest.raises(SystemExit, match="1pct/lift"):
        main(args)
    assert not output.exists()


def test_empty_validation_mask_stops_before_training_or_prior(tmp_path, monkeypatch):
    import train
    from experiments.simulation import run_lift

    data = tmp_path / "low.h5"
    write_examples(data, 32)
    monkeypatch.setenv("LIFT_SPLIT_POLICY", "temporal")
    with h5py.File(data, "r+") as f:
        # Leave the training and test peaks above the threshold.
        f["Sample_00008/full_concentration"][...] = 0.005
        f["Sample_00008/sparse_values"][...] = 0.005

    output = tmp_path / "run"
    options = ["--data-root", str(data), "--grid-size", "32", "--outdir", str(output)]
    message = r"quality.*strictly above --active-threshold 0\.005.*--best-metric rmse"
    monkeypatch.setattr("sys.argv", ["train", "--algo", "resnet", "--skip-final-test", *options])
    with pytest.raises(ValueError, match=message):
        train.main()
    with pytest.raises(ValueError, match=message):
        run_lift.prepare_diffusion_prior(run_lift.parse_args(options), {"1pct": data})
    assert not output.exists()


@pytest.mark.parametrize("metric,weight,peak,missing", [
    ("quality", 0.5, 0.006, None),
    ("quality", 0.0, 0.001, None),
    ("rmse", 0.5, 0.001, None),
    ("active_rmse", 0.0, 0.004, "--active-threshold"),
    ("high_rmse", 0.5, 0.02, "--high-threshold"),
    ("high_rmse", 0.5, 0.021, None),
])
def test_selection_checks_only_the_requested_mask(tmp_path, metric, weight, peak, missing):
    from train import check_selection_targets

    data = tmp_path / "windows.h5"
    write_examples(data, 32)
    with h5py.File(data, "r+") as f:
        field = f["Sample_00008/full_concentration"]
        field[...] = 0
        field[-1, 0, 0] = peak
    args = Namespace(best_metric=metric, quality_active_weight=weight,
                     active_threshold=0.005, high_threshold=0.02)
    validation = GasDataset(which="validation", data_root=data, return_sequence=True,
                            seq_len=4, window_stride=4, split_policy="temporal")
    try:
        if missing:
            with pytest.raises(ValueError, match=missing):
                check_selection_targets(validation, args)
        else:
            check_selection_targets(validation, args)
    finally:
        validation.reader.close()


def test_training_does_not_implicitly_resume(tmp_path, monkeypatch):
    import train

    ckpt = tmp_path / "checkpoints/latest_resnet.pth"
    ckpt.parent.mkdir()
    ckpt.touch()
    monkeypatch.setattr("sys.argv", ["train", "--algo", "resnet", "--data-root", "missing.h5",
                                     "--outdir", str(tmp_path)])
    with pytest.raises(FileExistsError, match="--resume"):
        train.main()
