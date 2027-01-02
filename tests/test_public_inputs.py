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


def test_training_does_not_implicitly_resume(tmp_path, monkeypatch):
    import train

    ckpt = tmp_path / "checkpoints/latest_resnet.pth"
    ckpt.parent.mkdir()
    ckpt.touch()
    monkeypatch.setattr("sys.argv", ["train", "--algo", "resnet", "--data-root", "missing.h5",
                                     "--outdir", str(tmp_path)])
    with pytest.raises(FileExistsError, match="--resume"):
        train.main()
