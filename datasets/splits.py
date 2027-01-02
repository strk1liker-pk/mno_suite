"""Assign simulation records before extracting windows."""

import hashlib
import json
import math
import os
from numbers import Integral


def split_policy():
    return os.getenv("LIFT_SPLIT_POLICY", "temporal")


def sample_keys(reader):
    """Map actual numeric sample IDs to keys, without guessing padding or wrapping."""
    keys = {}
    for key in reader:
        if not key.startswith("Sample_"):
            continue
        suffix = key.removeprefix("Sample_")
        if not suffix.isdecimal() or int(suffix) in keys:
            raise ValueError(f"Invalid or duplicate sample ID: {key}")
        keys[int(suffix)] = key
    if not keys:
        raise ValueError("No Sample_* groups found")
    return keys


def _temporal_splits(reader, keys):
    # A single timeline, shared by all layouts. Stored frame_end is inclusive.
    intervals = {}
    for idx, key in keys.items():
        group = reader[key]
        start = group.attrs.get("frame_start")
        end = group.attrs.get("frame_end")
        if not isinstance(start, Integral) or not isinstance(end, Integral):
            raise ValueError(f"{key}: temporal split requires integer frame_start and frame_end")
        start, stop = int(start), int(end) + 1
        if "full_concentration" not in group or not getattr(group["full_concentration"], "shape", None):
            raise ValueError(f"{key}: missing or invalid full_concentration")
        if stop <= start or stop - start != group["full_concentration"].shape[0]:
            raise ValueError(f"{key}: frame interval does not match the stored sequence")
        intervals[idx] = (start, stop)

    first = min(start for start, _ in intervals.values())
    span = max(stop for _, stop in intervals.values()) - first
    train_end = first + span * 8 // 10
    val_end = first + span * 9 // 10
    parts = {"training": [], "validation": [], "test": []}
    for idx in sorted(intervals, key=lambda i: (*intervals[i], i)):
        start, stop = intervals[idx]
        if stop <= train_end:
            parts["training"].append(idx)
        elif train_end <= start and stop <= val_end:
            parts["validation"].append(idx)
        elif val_end <= start:
            parts["test"].append(idx)
        # Windows spanning a boundary are deliberately excluded, not reassigned.
    if not all(parts.values()):
        raise ValueError("Temporal split leaves an empty partition; check frame coverage")
    return parts, (first, train_end, val_end, first + span), intervals


def _condition_splits(reader, keys):
    """Verify a preassigned split using LES identities and inlet conditions."""
    parts = {"training": [], "validation": [], "test": []}
    aliases = {"train": "training", "val": "validation"}
    owners, identities = {}, {}
    for idx in sorted(keys):
        name = keys[idx]
        attrs = reader[name].attrs

        def field(key):
            value = attrs.get(key)
            if isinstance(value, bytes):
                value = value.decode("utf-8")
            if value is None or str(value).strip().lower() in {"", "na", "nan", "none", "unknown", "null"}:
                raise ValueError(f"{name}: missing {key}")
            return str(value).strip()

        split = field("split").lower()
        split = aliases.get(split, split)
        if split not in parts:
            raise ValueError(f"{name}: invalid split {split!r}")
        run = field("les_run_id")
        direction = float(field("inlet_wind_direction_deg")) % 360.0
        friction = float(field("friction_velocity_m_s"))
        if not math.isfinite(direction) or not math.isfinite(friction) or friction < 0:
            raise ValueError(f"{name}: invalid inlet conditions")
        for identity in (("run", run), ("condition", direction, friction)):
            owner = owners.setdefault(identity, split)
            if owner != split:
                raise ValueError(f"{name}: {identity} occurs in both {owner} and {split}")
        parts[split].append(idx)
        identities[idx] = (run, direction, friction)
    return parts, None, identities


def partition_samples(reader, keys, policy, training_samples=0):
    if policy == "temporal":
        parts, bounds, identities = _temporal_splits(reader, keys)
    elif policy == "conditions":
        parts, bounds, identities = _condition_splits(reader, keys)
    else:
        raise ValueError(f"Unknown split policy {policy!r}; use temporal or conditions")
    if not all(parts.values()):
        raise ValueError(f"{policy} split leaves an empty partition")
    # Match membership across layouts and sampling ratios without hashing the observations.
    members = [(split, keys[idx], identities.get(idx)) for split, ids in parts.items() for idx in ids]
    signature = hashlib.sha256(json.dumps(members, separators=(",", ":")).encode()).hexdigest()
    # A smaller training budget must never move validation or test records.
    if training_samples is not None and training_samples < 0:
        raise ValueError("training_samples must be nonnegative")
    if training_samples is not None and training_samples > 0:
        parts["training"] = parts["training"][:training_samples]
    return parts, {"policy": policy, "frame_bounds": bounds, "membership_sha256": signature}


def read_partition(path):
    """Read the same split metadata used by the loader without loading tensors."""
    import h5py

    with h5py.File(path, "r") as reader:
        return partition_samples(reader, sample_keys(reader), split_policy())[1]


def check_partition(checkpoint, expected):
    """Match the partition used to fit the checkpoint to the evaluation data."""
    saved = checkpoint.get("data_partition")
    if expected.get("policy") not in {"temporal", "conditions"} or saved != expected:
        raise ValueError(f"Checkpoint partition {saved} does not match {expected}")
