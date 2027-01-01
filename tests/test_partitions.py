"""Small synthetic HDF5 records exercise the public loader without research data."""
from unittest.mock import patch

import h5py
import numpy as np
import pytest

from datasets.gas import GasDataset, build_loaders
from datasets.splits import check_partition, partition_samples, read_partition, sample_keys


@pytest.fixture
def windows(tmp_path):
    path = tmp_path / "windows.h5"
    with h5py.File(path, "w") as reader:
        # Two layouts per overlapping window, with non-contiguous IDs.
        for i in range(78):
            start = i // 2
            group = reader.create_group(f"Sample_{2 * i + 1:06d}")
            group.attrs.update(frame_start=start, frame_end=start + 1)
            group["full_concentration"] = np.full((2, 2, 2), start)
            group["sparse_coords"] = np.zeros((1, 2))
            group["sparse_values"] = np.zeros((2, 1, 1))
            group["wind_u"] = group["wind_v"] = np.zeros(2)
            group["source_mask"] = np.zeros((2, 2))
    return path


def test_budget_does_not_shift_holdouts(windows):
    policy = "temporal"
    with h5py.File(windows) as reader:
        keys = sample_keys(reader)
        full, _ = partition_samples(reader, keys, policy)
        capped, _ = partition_samples(reader, keys, policy, training_samples=3)
        assert capped == dict(full, training=full["training"][:3])
        assert len(set().union(*full.values())) == sum(map(len, full.values()))
        with pytest.raises(ValueError, match="Unknown split policy"):
            partition_samples(reader, keys, "records")


def test_temporal_loader_discards_both_layouts_at_each_boundary(windows):
    with patch.dict("os.environ", LIFT_SPLIT_POLICY="temporal"):
        loaders = build_loaders(2, 0, 2, data_root=windows, num_workers=0, seq_len=2)
    try:
        assert [len(loader.dataset) for loader in loaders] == [62, 6, 6]
        bounds = [0, 32, 36, 40]
        for loader, lo, hi in zip(loaders, bounds, bounds[1:]):
            dataset = loader.dataset
            assert dataset.data_partition["frame_bounds"] == tuple(bounds)
            for idx in dataset.sample_ids:
                attrs = dataset.reader[dataset.sample_keys[idx]].attrs
                assert lo <= attrs["frame_start"] <= attrs["frame_end"] < hi
        assert next(iter(loaders[1]))[0][:, 0, 0, 0, 0].tolist() == [32, 32]
    finally:
        for loader in loaders:
            loader.dataset.reader.close()


def test_temporal_never_guesses_missing_or_wrong_frame_identifiers(windows):
    with h5py.File(windows, "r+") as reader:
        attrs = reader["Sample_000001"].attrs
        del attrs["frame_start"]
        with pytest.raises(ValueError, match="frame_start"):
            partition_samples(reader, sample_keys(reader), "temporal")
        attrs["frame_start"] = -2
        with pytest.raises(ValueError, match="interval"):
            partition_samples(reader, sample_keys(reader), "temporal")


def test_reject_ambiguous_ids_and_missing_files(tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        sample_keys(["Sample_1", "Sample_001"])
    with pytest.raises(FileNotFoundError):
        GasDataset(data_root=tmp_path / "missing.h5")


def test_temporal_checkpoint_must_match():
    temporal = {"policy": "temporal", "frame_bounds": (0, 32, 36, 40)}
    records = {"policy": "records", "frame_bounds": None}
    with pytest.raises(ValueError, match="partition"):
        check_partition({}, records)
    check_partition({"data_partition": temporal}, temporal)
    for saved in [None, records, dict(temporal, frame_bounds=(1, 33, 37, 41))]:
        with pytest.raises(ValueError, match="partition"):
            check_partition({"data_partition": saved}, temporal)


def test_default_membership_covers_each_layout(windows, monkeypatch):
    monkeypatch.delenv("LIFT_SPLIT_POLICY", raising=False)
    initial = read_partition(windows)
    assert initial["policy"] == "temporal"
    with h5py.File(windows, "r+") as data:
        data["Sample_000001"].attrs.update(frame_start=1, frame_end=2)
    changed = read_partition(windows)
    assert initial["frame_bounds"] == changed["frame_bounds"]
    with pytest.raises(ValueError, match="partition"):
        check_partition({"data_partition": initial}, changed)


def test_condition_split_uses_run_and_inlet_pair(tmp_path):
    with h5py.File(tmp_path / "groups.h5", "w") as data:
        for i, split in enumerate(("train", "train", "val", "test")):
            data.create_group(f"Sample_{i}").attrs.update(
                split=split, les_run_id=split, inlet_wind_direction_deg=(0, 0, 30, 60)[i],
                friction_velocity_m_s=0.5,
            )
        keys = sample_keys(data)
        parts, _ = partition_samples(data, keys, "conditions")
        assert parts == {"training": [0, 1], "validation": [2], "test": [3]}
        attrs = data["Sample_3"].attrs
        attrs["les_run_id"] = "val"
        with pytest.raises(ValueError, match="run"):
            partition_samples(data, keys, "conditions")
        attrs.update(les_run_id="test", inlet_wind_direction_deg=360)
        with pytest.raises(ValueError, match="condition"):
            partition_samples(data, keys, "conditions")
        attrs["les_run_id"] = ""
        with pytest.raises(ValueError, match="les_run_id"):
            partition_samples(data, keys, "conditions")


@pytest.mark.parametrize("start,reason", [(9, "Missing source frames"), (7, "conflicting data")])
def test_source_timeline_integrity(tmp_path, monkeypatch, start, reason):
    from datasets.preparation import expand_avbp_windows_smooth as preparation

    path = tmp_path / "source.h5"
    with h5py.File(path, "w") as data:
        for i, begin in enumerate((0, start)):
            group = data.create_group(f"Sample_{i}")
            group.attrs.update(frame_start=begin, frame_end=begin + 7)
            group["full_concentration"] = np.full((8, 2, 2), i)
            group["wind_u"] = group["wind_v"] = np.zeros(8)
            group["source_mask"] = np.zeros((2, 2))
    monkeypatch.setattr(preparation, "INPUT_H5", str(path))
    with pytest.raises(ValueError, match=reason):
        preparation.recover_full_sequence()
