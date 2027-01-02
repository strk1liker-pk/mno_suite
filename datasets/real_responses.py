"""Sensor layout, release normalization and experiment identity."""

import hashlib
import json
import math
import re
from pathlib import Path


def load_layout(path, *, allow_example=False):
    """Coordinates are normalized Cartesian (x, y), with origin at bottom left."""
    if path is None:
        raise ValueError("Specify --layout with your own sensor layout JSON.")
    config = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict):
        raise ValueError("Expected a JSON object for the sensor layout")
    if config.get("example_only", False) is not False and not allow_example:
        raise ValueError("The example layout is for interface tests only. Supply your own --layout.")
    sensors = config.get("sensors")
    if not isinstance(sensors, list) or len(sensors) < 2:
        raise ValueError("Provide at least two sensors in the layout")
    ids, positions = set(), set()
    for sensor in sensors:
        if not isinstance(sensor, dict):
            raise ValueError("Each sensor must have an id and xy")
        key, xy = sensor.get("id"), sensor.get("xy")
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", key) or key in ids:
            raise ValueError(f"Expected unique sensor ids using letters, digits, _ or -: {key!r}")
        if (not isinstance(xy, list) or len(xy) != 2
                or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in xy)
                or tuple(xy) in positions):
            raise ValueError(f"Sensor {key}: expected a distinct [x,y] in the unit square")
        ids.add(key)
        positions.add(tuple(xy))
    return config


def sensor_ids(layout):
    return [sensor["id"] for sensor in layout["sensors"]]


def fresh_output(path):
    """Do not merge experimental products into an existing run."""
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {path}")


def validate_rows(rows, sensors):
    if not rows:
        raise ValueError("Expected nonempty sensor readings")
    required = {"experiment_id", "time_sec", "wind_direction_deg", "wind_speed"}
    required.update(f"gas_{s}_rel" for s in sensors)
    missing = required.difference(rows[0])
    if missing:
        raise ValueError(f"Missing sensor CSV columns: {sorted(missing)}")
    seen = set()
    for row in rows:
        group = row["experiment_id"]
        if not group or not group.strip() or "|" in group:
            raise ValueError("Expected a nonempty experiment_id without '|'")
        for key in required - {"experiment_id"}:
            try:
                value = float(row[key])
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid {key} in release {group}") from exc
            if not math.isfinite(value):
                raise ValueError(f"Nonfinite {key} in release {group}")
        sample = group, float(row["time_sec"])
        if sample in seen:
            raise ValueError(f"Duplicate release/time pair: {sample}")
        seen.add(sample)


def input_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_parameters(args, **overrides):
    keys = ("seq_len", "stride", "eval_stride", "epochs", "batch_size", "hidden_dim",
            "num_layers", "dropout", "lr", "weight_decay", "loss", "delta_loss_weight")
    return {k: overrides[k] if k in overrides else getattr(args, k) for k in keys}


def check_cached_run(row, digest, parameters):
    if (not row.get("response_scale") or row.get("input_sha256") != digest
            or any(row.get(k) != str(v) for k, v in parameters.items())):
        raise ValueError("Cached run differs from the requested data or settings; choose a new output directory")


def response(row, sensor):
    key = f"gas_{sensor}_rel"
    if key not in row:
        raise ValueError(f"Missing background-corrected response: {key}")
    value = float(row[key])
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite response: {key}")
    return value


def fit_response_scale(rows, sensors):
    scale = max((abs(response(row, ch)) for row in rows for ch in sensors), default=0.0)
    if scale <= 0:
        raise ValueError("Training responses have no nonzero amplitude")
    return scale


def normalize_responses(rows, scale, sensors):
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Expected a finite positive response scale")
    for row in rows:
        for ch in sensors:
            row[f"gas_{ch}_norm"] = response(row, ch) / scale
