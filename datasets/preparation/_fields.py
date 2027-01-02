"""Common checks and sparse sampling for structured concentration windows."""
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from datasets.splits import sample_keys


def ordered_keys(reader):
    if not reader.attrs.get("generation_complete", True):
        raise ValueError(f"Incomplete source dataset: {reader.filename}")
    keys = sample_keys(reader)
    return [keys[i] for i in sorted(keys)]


def source_link(source, target):
    """Keep references valid when the input and output trees move together."""
    try:
        return Path(os.path.relpath(source.resolve(), target.parent.resolve())).as_posix()
    except ValueError:  # Different Windows drives have no relative path.
        return source.resolve().as_posix()


def sparse_values(full_concentration, coords, seed, noise_rel, noise_abs):
    """Gather normalized concentrations, then add the specified observation noise."""
    if not np.isfinite([noise_rel, noise_abs]).all() or min(noise_rel, noise_abs) < 0:
        raise ValueError("Noise scales must be finite and nonnegative")
    values = full_concentration[:, coords[:, 1], coords[:, 0]].astype(np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite concentration at a sensor location")
    if noise_rel or noise_abs:
        noise_std = noise_rel * values + noise_abs
        values = values + np.random.default_rng(seed).normal(0.0, noise_std, size=values.shape)
    return np.clip(values, 0.0, 1.0).astype(np.float32)[..., None]


@contextmanager
def new_dataset(path: Path):
    """Publish a complete file without replacing a previous or concurrent run."""
    if path.exists():
        raise FileExistsError(f"Choose a new output path: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        temp = Path(staging) / "dataset.h5"
        with h5py.File(temp, "x") as target:
            yield target
            target.attrs["generation_complete"] = True
        os.link(temp, path)
