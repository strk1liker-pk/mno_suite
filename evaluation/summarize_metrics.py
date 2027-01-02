from __future__ import annotations

import argparse
import csv
from pathlib import Path


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def collect_learned(paper_root: Path, split: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in sorted(paper_root.rglob("summary_mean_std.csv")):
        for row in read_csv_rows(path):
            if row.get("split") != split or row.get("sample_count_ok") != "yes":
                continue
            if row.get("load_mode") != "strict" or row.get("split_policy") not in {"conditions", "temporal"}:
                continue
            row = dict(row)
            row["source"] = "learned"
            row["summary_path"] = str(path)
            rows.append(row)
    return rows


def mark_sample_count(rows: list[dict[str, str]], expected_samples: int | None) -> None:
    for row in rows:
        samples_text = str(row.get("samples", "")).strip()
        existing_expected = str(row.get("expected_samples", "")).strip()
        row["expected_samples"] = existing_expected or (str(expected_samples) if expected_samples else "")
        try:
            samples = int(samples_text)
            expected = int(row["expected_samples"])
        except ValueError:
            row["sample_count_ok"] = "unknown"
            continue
        complete = samples == expected and samples > 0 and expected_samples in (None, samples)
        row["sample_count_ok"] = "yes" if complete and row.get("sample_count_ok") != "no" else "no"


def collect_traditional(traditional_root: Path, split: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    pattern = f"traditional_all_methods_{split}_metrics.csv"
    for path in sorted(traditional_root.glob(f"*/{pattern}")):
        for row in read_csv_rows(path):
            if (row.get("split") != split or row.get("status") != "ok"
                    or row.get("split_policy") not in {"conditions", "temporal"}
                    or not row.get("GradRMSE_unit_mean")):
                continue
            row = dict(row)
            row["model"] = row.get("method", "")
            row["algo"] = row.get("method", "")
            row["source"] = "traditional"
            row["summary_path"] = str(path)
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paper-root", type=Path, help="Directory of learned model evaluations")
    parser.add_argument("--traditional-root", type=Path)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--expected-samples", type=int)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()

    for folder in (args.paper_root, args.traditional_root):
        if folder is not None and not folder.is_dir():
            raise NotADirectoryError(folder)
    learned_rows = collect_learned(args.paper_root, args.split) if args.paper_root else []
    traditional_rows = collect_traditional(args.traditional_root, args.split) if args.traditional_root else []
    mark_sample_count(learned_rows, args.expected_samples)
    mark_sample_count(traditional_rows, args.expected_samples)
    learned_rows = [row for row in learned_rows if row["sample_count_ok"] == "yes"]
    traditional_rows = [row for row in traditional_rows if row["sample_count_ok"] == "yes"]
    all_rows = learned_rows + traditional_rows
    if not all_rows:
        parser.error("No complete evaluations in the supplied directories")
    if any(args.outdir.glob("*_summary_mean_std.csv")):
        raise FileExistsError(f"Summary already exists in {args.outdir}")
    write_rows(args.outdir / "learned_summary_mean_std.csv", learned_rows)
    write_rows(args.outdir / "traditional_summary_mean_std.csv", traditional_rows)
    write_rows(args.outdir / "all_methods_summary_mean_std.csv", all_rows)
    print(f"[Saved] {args.outdir / 'all_methods_summary_mean_std.csv'}")


if __name__ == "__main__":
    main()
