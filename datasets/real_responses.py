"""One background-corrected voltage scale per training partition."""

import hashlib
import math


SENSORS = ["1001", "1002", "1003", "1004", "1005", "1023", "1024", "1025", "1006"]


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


def fit_response_scale(rows):
    scale = max((abs(response(row, ch)) for row in rows for ch in SENSORS), default=0.0)
    if scale <= 0:
        raise ValueError("Training responses have no nonzero amplitude")
    return scale


def normalize_responses(rows, scale):
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Expected a finite positive response scale")
    for row in rows:
        for ch in SENSORS:
            row[f"gas_{ch}_norm"] = response(row, ch) / scale
