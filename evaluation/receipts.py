"""Match an evaluation to the requested inputs before reusing its CSV files."""
import csv
from pathlib import Path

from datasets.splits import read_partition


def matches_evaluation(path: Path, data_root: Path, checkpoint: Path, **fields) -> bool:
    samples = path.with_name("per_sample_metrics.csv")
    if not all(p.is_file() for p in (path, samples, checkpoint, data_root)):
        return False
    try:
        with path.open(encoding="utf-8", newline="") as stream:
            row = next(csv.DictReader(stream), None)
        if not row or row.get("sample_count_ok") != "yes":
            return False
        if any(row.get(key) != str(value) for key, value in fields.items()):
            return False
        if Path(row["data_root"]).resolve() != data_root.resolve() or Path(row["checkpoint"]).resolve() != checkpoint.resolve():
            return False
        if min(path.stat().st_mtime_ns, samples.stat().st_mtime_ns) < max(
            data_root.stat().st_mtime_ns, checkpoint.stat().st_mtime_ns
        ):
            return False
        if row.get("load_mode") not in {"strict", "resolution_transfer"}:
            return False
        with samples.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if not {"les_run_id", "frame_start", "GradRMSE_unit"}.issubset(reader.fieldnames or []):
                return False
            count = sum(1 for _ in reader)
        if count != int(row["expected_samples"]) or count != int(row["samples"]) or count == 0:
            return False
        partition = read_partition(data_root)
    except (KeyError, OSError, csv.Error, TypeError, ValueError):
        return False
    return (row.get("split_policy") == partition["policy"]
            and row.get("membership_sha256") == partition["membership_sha256"])
