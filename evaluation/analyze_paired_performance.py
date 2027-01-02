"""Paired reconstruction comparisons with independent LES runs as sampling units."""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from statistics import fmean
from pathlib import Path


METRICS = ("RMSE", "MAE", "GradRMSE", "SSIM")


def read_one(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        row = next(csv.DictReader(stream), None)
    if row is None:
        raise ValueError(f"Empty CSV: {path}")
    return row


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"Empty CSV: {path}")
    return rows


def parse_baseline(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Use NAME=RUN_DIR for --baseline.")
    name, path = value.split("=", 1)
    if not name.strip() or not path.strip():
        raise argparse.ArgumentTypeError("Use NAME=RUN_DIR for --baseline.")
    return name.strip(), Path(path.strip())


def holm_adjust(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    adjusted = [0.0] * len(values)
    previous = 0.0
    count = len(values)
    for rank, index in enumerate(order):
        current = min(1.0, (count - rank) * values[index])
        previous = max(previous, current)
        adjusted[index] = previous
    return adjusted


def load_run(name: str, run_dir: Path):
    summary = read_one(run_dir / "summary_mean_std.csv")
    rows = read_rows(run_dir / "per_sample_metrics.csv")
    if summary.get("sample_count_ok", "").lower() != "yes":
        raise ValueError(f"Incomplete evaluation: {name}")
    if any(summary.get(key) != "0" for key in ("missing_keys", "unexpected_keys")):
        raise ValueError(f"Expected a fully loaded checkpoint: {name}")
    data = {}
    for row in rows:
        if not row.get("record") or not row.get("offset"):
            raise ValueError(f"Missing record or offset: {name}")
        index = row["record"], int(row["offset"])
        if index in data:
            raise ValueError(f"Duplicate window {index}: {name}")
        values = {metric: float(row[metric]) for metric in METRICS}
        if not all(map(math.isfinite, values.values())):
            raise ValueError(f"Nonfinite metric: {name}/{index}")
        run = (row.get("les_run_id") or "").strip()
        if run.lower() in {"none", "null", "na", "nan", "unknown"}:
            run = ""
        data[index] = dict(values, les_run_id=run, frame_start=row.get("frame_start", ""))
    if len(data) < 2 or len(data) != int(summary["samples"]) or len(data) != int(summary["expected_samples"]):
        raise ValueError(f"Sample count mismatch: {name}")
    for metric in METRICS:
        observed = sum(row[metric] for row in data.values()) / len(data)
        expected = float(summary[f"{metric}_mean"])
        if not math.isclose(observed, expected, rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError(f"Summary/per-sample mismatch: {name}/{metric}")
    return summary, data


def same_protocol(reference: dict[str, str], candidate: dict[str, str], name: str) -> None:
    for field in ("ratio", "split", "samples", "grid_size", "data_root", "seq_len", "stride",
                  "split_policy", "membership_sha256", "statistical_unit"):
        if not reference.get(field) or reference.get(field) != candidate.get(field):
            raise ValueError(
                f"Protocol mismatch for {name}: {field}="
                f"{candidate.get(field)!r}, reference={reference.get(field)!r}"
            )


def run_means(reference, baseline, metric):
    """Give equal weight to layouts within a window and windows within a run."""
    by_run = defaultdict(lambda: defaultdict(list))
    for key in sorted(reference):
        a, b = reference[key], baseline[key]
        run, start = a["les_run_id"], a["frame_start"]
        if (run, start) != (b["les_run_id"], b["frame_start"]):
            raise ValueError(f"Run or frame mismatch for {key}")
        by_run[run][int(start) if start != "" else key].append((a[metric], b[metric]))
    if "" in by_run:
        return [(reference[k][metric], baseline[k][metric]) for k in sorted(reference)], "window_descriptive"
    pairs = []
    for run in sorted(by_run):
        windows = by_run[run].values()
        pairs.append(tuple(fmean(fmean(pair[i] for pair in layouts) for layouts in windows)
                           for i in range(2)))
    return pairs, "les_run"


def bootstrap_ci(difference):
    import numpy as np

    rng = np.random.default_rng(42)
    means = np.concatenate([rng.choice(difference, size=(100, len(difference))).mean(axis=1)
                            for _ in range(100)])
    return np.quantile(means, [0.025, 0.975])


def rank_biserial(differences, stats) -> float:
    nonzero = differences[differences != 0]
    if len(nonzero) == 0:
        return 0.0
    ranks = stats.rankdata(abs(nonzero), method="average")
    positive = float(ranks[nonzero > 0].sum())
    negative = float(ranks[nonzero < 0].sum())
    return (positive - negative) / (positive + negative)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, rows: list[dict[str, object]]) -> None:
    lines = [
        "| Baseline | Metric | Unit | Pairs | LIFT mean | Baseline mean | Relative gain (%) | "
        "Paired difference [95% CI] | t-test p (Holm) | Cohen's dz | "
        "Wilcoxon p (Holm) | Rank-biserial |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['baseline']} | {row['metric']} | {row['unit']} | {row['n_pairs']} | "
            f"{row['reference_mean']:.6g} | "
            f"{row['baseline_mean']:.6g} | {row['relative_gain_percent']:.3f} | "
            f"{row['mean_difference_favoring_reference']:.6g} "
            f"[{row['ci95_low']:.6g}, {row['ci95_high']:.6g}] | "
            f"{row['paired_t_p_holm']:.3g} | {row['cohens_dz']:.3f} | "
            f"{row['wilcoxon_p_holm']:.3g} | {row['rank_biserial']:.3f} |"
            .replace(" nan ", " NA ").replace("[nan, nan]", "NA")
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="LIFT run directory")
    parser.add_argument("--baseline", action="append", type=parse_baseline, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=METRICS,
        default=["RMSE"],
        help="Metrics included in the paired hypothesis family. Default: RMSE.",
    )
    parser.add_argument("--expected-reference-rmse", type=float)
    parser.add_argument("--expected-tolerance", type=float, default=5e-7)
    args = parser.parse_args()

    import numpy as np
    from scipy import stats

    reference_summary, reference_data = load_run("LIFT", args.reference)
    if args.expected_reference_rmse is not None:
        actual = float(reference_summary["RMSE_mean"])
        if abs(actual - args.expected_reference_rmse) > args.expected_tolerance:
            raise ValueError(
                f"Wrong LIFT result directory: RMSE={actual:.9g}, expected "
                f"{args.expected_reference_rmse:.9g} +/- {args.expected_tolerance:g}."
            )

    results: list[dict[str, object]] = []
    reference_indices = sorted(reference_data)
    for baseline_name, baseline_dir in args.baseline:
        baseline_summary, baseline_data = load_run(baseline_name, baseline_dir)
        same_protocol(reference_summary, baseline_summary, baseline_name)
        if sorted(baseline_data) != reference_indices:
            raise ValueError(f"Window identities differ: {baseline_name}")
        for metric in args.metrics:
            pairs, unit = run_means(reference_data, baseline_data, metric)
            reference, baseline = np.asarray(pairs).T
            infer = unit == "les_run" and len(pairs) >= 2
            difference = reference - baseline if metric == "SSIM" else baseline - reference
            mean_difference = float(difference.mean())
            sd_difference = float(difference.std(ddof=1)) if infer else math.nan
            low, high = bootstrap_ci(difference) if infer else (math.nan, math.nan)
            if sd_difference > 0:
                t_result = stats.ttest_1samp(difference, popmean=0.0)
                statistic, t_p = float(t_result.statistic), float(t_result.pvalue)
            else:
                statistic, t_p = math.nan, math.nan
            wilcoxon_p = math.nan
            if infer:
                wilcoxon_p = (float(stats.wilcoxon(difference, alternative="two-sided", zero_method="wilcox").pvalue)
                              if np.any(difference) else 1.0)
            baseline_mean = float(baseline.mean())
            results.append({
                "baseline": baseline_name,
                "metric": metric,
                "unit": unit,
                "n_windows": len(reference_indices),
                "n_pairs": len(difference),
                "ci_method": "paired_run_bootstrap" if infer else "descriptive_only",
                "difference_definition": "LIFT-baseline" if metric == "SSIM" else "baseline-LIFT",
                "reference_mean": float(reference.mean()),
                "baseline_mean": baseline_mean,
                "relative_gain_percent": mean_difference / abs(baseline_mean) * 100.0 if baseline_mean else math.nan,
                "mean_difference_favoring_reference": mean_difference,
                "ci95_low": low,
                "ci95_high": high,
                "paired_t_statistic": statistic,
                "paired_t_p": t_p,
                "paired_t_p_holm": 0.0,
                "cohens_dz": mean_difference / sd_difference if sd_difference else math.nan,
                "wilcoxon_p": wilcoxon_p,
                "wilcoxon_p_holm": 0.0,
                "rank_biserial": rank_biserial(difference, stats) if infer else math.nan,
            })

    for raw_key, adjusted_key in (
        ("paired_t_p", "paired_t_p_holm"),
        ("wilcoxon_p", "wilcoxon_p_holm"),
    ):
        values = [float(row[raw_key]) for row in results]
        adjusted = holm_adjust([v if math.isfinite(v) else 1.0 for v in values])
        for row, value, raw in zip(results, adjusted, values):
            row[adjusted_key] = value if math.isfinite(raw) else math.nan

    if any((args.outdir / f"paired_significance.{ext}").exists() for ext in ("csv", "md")):
        raise FileExistsError(f"Paired statistics already exist in {args.outdir}")
    write_csv(args.outdir / "paired_significance.csv", results)
    write_markdown(args.outdir / "paired_significance.md", results)
    print(f"[Verified] windows={len(reference_data)} unit={unit} pairs={len(pairs)} comparisons={len(results)}", flush=True)
    print(f"[Saved] {args.outdir / 'paired_significance.csv'}", flush=True)
    print(f"[Saved] {args.outdir / 'paired_significance.md'}", flush=True)


if __name__ == "__main__":
    main()
