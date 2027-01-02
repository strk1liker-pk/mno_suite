"""Exercise data preparation and fixed-checkpoint protocols without model training."""
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from datasets.preparation import augment_source_variants as variants
from datasets.preparation import build_sparse_windows as windows
from datasets.preparation import generate_layouts as layouts
from datasets.preparation import generate_resolutions as resolutions
from datasets.splits import read_partition
from experiments.generalization import run_lift_generalization as transfer
from tools.audit_datasets import discover, inspect_file


@pytest.fixture
def sparse_file(tmp_path):
    path = tmp_path / "user-input.hdf5"
    with h5py.File(path, "w") as data:
        for i in range(10):
            group = data.create_group(f"Sample_{10 + 3 * i}")
            group.attrs.update(les_run_id="one", frame_start=2 * i, frame_end=2 * i + 1)
            c = np.arange(128, dtype=np.float32).reshape(2, 8, 8) / 128
            group["full_concentration"] = c
            group["wind_u"] = np.ones(2)
            group["wind_v"] = np.zeros(2)
            group["source_mask"] = np.zeros((8, 8))
            group["sparse_coords"] = np.array([[0, 0], [7, 7]])
            group["sparse_values"] = c[:, [0, 7], [0, 7], None]
    return path


@pytest.mark.parametrize("family", ["random", "linear", "sobol"])
def test_layout_recomputes_observations_without_changing_split(sparse_file, tmp_path, family):
    out = tmp_path / "nested" / f"layout_{family}_seed7.h5"
    params = (sparse_file, out, family, 7, "horizontal", 2, 0., 0.)
    layouts.build_layout_file(*params)
    assert read_partition(out) == read_partition(sparse_file)
    with h5py.File(out) as data:
        assert not Path(data.attrs["source_dataset"]).is_absolute()
        coords = data["Sample_10/sparse_coords"][:]
        assert coords.shape == (2, 2)
        for sample in data.values():
            x, y = coords.T
            assert np.array_equal(sample["sparse_coords"][:], coords)
            assert np.array_equal(sample["sparse_values"][:, :, 0], sample["full_concentration"][:][:, y, x])
    with pytest.raises(FileExistsError):
        layouts.build_layout_file(*params)


def test_resolution_preserves_sensor_values_and_detects_changes(sparse_file, tmp_path):
    out = tmp_path / "custom_4.h5"
    resolutions.create_dataset(sparse_file, out, 4, "bilinear", None, 10)
    args = transfer.parse_args([
        "--checkpoint", "weights.pt", "--axes", "resolution", "--data-root", str(sparse_file),
        "--resolution-dir", str(tmp_path), "--resolution-template", "custom_{grid_size}.h5",
        "--resolutions", "4", "--grid-size", "8",
    ])
    tasks = transfer.build_tasks(args)
    transfer.validate_target_datasets(args, tasks)
    assert read_partition(out) == read_partition(sparse_file)
    assert "--resolution-transfer" in transfer.eval_command(args, tasks[0])
    with pytest.raises(FileExistsError):
        resolutions.create_dataset(sparse_file, out, 4, "bilinear", None, 10)
    with h5py.File(out, "r+") as data:
        data["Sample_10/sparse_values"][0, 0, 0] += 1
    with pytest.raises(ValueError, match="readings"):
        transfer.validate_target_datasets(args, tasks)


def test_reject_different_timeline_with_matching_ids(sparse_file, tmp_path):
    path = tmp_path / "layout_random_seed7.h5"
    layouts.build_layout_file(sparse_file, path, "random", 7, "horizontal", 2, 0., 0.)
    args = transfer.parse_args(["--axes", "layout", "--checkpoint", "weights.pt",
                                "--data-root", str(sparse_file), "--layout-dir", str(tmp_path),
                                "--layout-seeds", "7", "--grid-size", "8"])
    task = transfer.build_tasks(args)[0]
    transfer.validate_target_datasets(args, [task])
    with h5py.File(path, "r+") as target:
        target["Sample_10"].attrs["les_run_id"] = "different"
    with pytest.raises(ValueError, match="les_run_id"):
        transfer.validate_target_datasets(args, [task])


def test_custom_sparse_windows_and_temporal_isolation(sparse_file, tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "windows", "--data-root", str(sparse_file), "--outdir", str(tmp_path),
        "--data-template", "grid{grid_size}_{ratio}.hdf5", "--ratios", "0.125", "0.25",
        "--masks-per-window", "2", "--seq-len", "2", "--stride", "2",
        "--noise-rel", "0", "--noise-abs", "0",
    ])
    windows.main()
    a, b = tmp_path / "grid8_12p5pct.hdf5", tmp_path / "grid8_25pct.hdf5"
    assert read_partition(a) == read_partition(b)
    with h5py.File(a) as data:
        assert data.attrs["num_sparse_sensors"] == 8 and len(data) == 20
        sample = data["Sample_00000"]
        assert sample.attrs["les_run_id"] == "one"
        x, y = sample["sparse_coords"][:].T
        np.testing.assert_array_equal(sample["sparse_values"][:, :, 0], sample["full_concentration"][:][:, y, x])
    with pytest.raises(FileExistsError):
        windows.main()


def test_source_variants_preserve_identity_and_wind_orientation(sparse_file, tmp_path, monkeypatch):
    out = tmp_path / "mirrored.hdf5"
    monkeypatch.setattr(sys, "argv", [
        "variants", "--data-root", str(sparse_file), "--output-h5", str(out),
        "--variants", "mirror_x", "--noise-rel", "0", "--noise-abs", "0",
    ])
    variants.main()
    with h5py.File(sparse_file) as raw, h5py.File(out) as data:
        sample = data["Sample_00000"]
        assert sample.attrs["source_sample"] == "Sample_10"
        np.testing.assert_array_equal(sample["full_concentration"][:], raw["Sample_10/full_concentration"][:][:, :, ::-1])
        np.testing.assert_array_equal(sample["wind_u"][:], -raw["Sample_10/wind_u"][:])


def test_explicit_paths_and_templates(tmp_path):
    cli = ["--checkpoint", "weights.pt", "--axes", "ratio", "--ratio-targets", "0.5pct", "2pct",
           "--data-dir", str(tmp_path), "--data-template", "series-{ratio}.h5"]
    args = transfer.parse_args(cli)
    tasks = transfer.build_tasks(args)
    assert args.source_data == tmp_path / "series-1pct.h5"
    assert [t.data_root.name for t in tasks] == ["series-0p5pct.h5", "series-2pct.h5"]
    with pytest.raises(ValueError):
        transfer.build_tasks(transfer.parse_args([*cli, "--data-root", "one.h5"]))


def test_failed_evaluation_never_retries_or_accepts_old_outputs(tmp_path, monkeypatch):
    args = transfer.parse_args(["--checkpoint", "weights.pt", "--outdir", str(tmp_path),
                                "--axes", "ratio", "--ratio-targets", "2pct",
                                "--data-root", "explicit.hdf5", "--eval-batch-size", "23"])
    task, = transfer.build_tasks(args)
    calls = []

    def fail(command, check):
        assert check
        calls.append(command)
        raise subprocess.CalledProcessError(137, command)

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        transfer.run_task(args, task)
    (tmp_path / "runs" / task.name).mkdir(parents=True)
    with pytest.raises(FileExistsError):
        transfer.run_task(args, task)
    command, = calls
    assert command[command.index("--batch-size") + 1] == "23"
    assert Path(command[command.index("--data-root") + 1]) == Path("explicit.hdf5")


def test_audit_uses_content_and_only_explicit_paths(sparse_file, tmp_path):
    assert discover([tmp_path]) == [sparse_file.resolve()]
    assert inspect_file(sparse_file, 0)["role"] == "sparse observations"
    with pytest.raises(FileNotFoundError):
        discover([sparse_file, tmp_path / "missing.h5"])


def test_invalid_sample_does_not_publish_partial_result(sparse_file, tmp_path):
    with h5py.File(sparse_file, "r+") as data:
        data["Sample_13/sparse_coords"][0, 1] = -1
    out = tmp_path / "layout.h5"
    with pytest.raises(ValueError, match="sparse_coords"):
        layouts.build_layout_file(sparse_file, out, "random", 1, "horizontal", 2, 0., 0.)
    assert not out.exists()
