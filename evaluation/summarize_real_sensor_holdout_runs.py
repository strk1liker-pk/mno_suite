import argparse
import csv
import math
from pathlib import Path
from statistics import fmean


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def parse_run_root(text):
    if "=" not in text:
        path = Path(text)
        return path.name, path
    name, path = text.split("=", 1)
    return name.strip(), Path(path.strip())


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def collect_rows(run_roots):
    rows = []
    for run_name, run_root in run_roots:
        summary_path = run_root / "all_summary.csv"
        if not summary_path.exists():
            print(f"skip missing summary: {summary_path}")
            continue
        for row in read_csv(summary_path):
            if row.get("status") not in {"done", "skipped_done", ""}:
                continue
            row = dict(row)
            row["run_name"] = run_name
            row["model_label"] = f"{row['model']}@{run_name}"
            rows.append(row)
    return rows


def setting_means(rows):
    groups = {}
    for row in rows:
        key = (row["model_label"], int(row["observed_count"]))
        groups.setdefault(key, []).append(row)
    means = []
    for (label, observed), runs in groups.items():
        protocols = {(r.get("input_sha256"), r.get("protocol"), r.get("test_experiments"),
                      r.get("seq_len"), r.get("eval_stride")) for r in runs}
        if len(protocols) != 1:
            raise ValueError(f"Mixed protocols for {label}, observed={observed}")
        item = dict(model_label=label, observed_count=observed, runs=len(runs))
        for metric in ("test_mae", "test_rmse", "test_pearson"):
            values = [float(row[metric]) for row in runs]
            if not all(map(math.isfinite, values)):
                raise ValueError(f"Invalid {metric} for {label}")
            item[metric] = fmean(values)
        means.append(item)
    return means


def plot_metric(rows, outdir):
    import matplotlib.pyplot as plt

    outdir.mkdir(parents=True, exist_ok=True)
    observed_counts = sorted({int(row["observed_count"]) for row in rows}, reverse=True)
    labels = sorted({row["model_label"] for row in rows})
    metrics = [
        ("test_rmse", "Test RMSE (lower is better)"),
        ("test_mae", "Test MAE (lower is better)"),
        ("test_pearson", "Test Pearson (higher is better)"),
    ]
    width = 0.8 / max(1, len(labels))
    x = list(range(len(observed_counts)))
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8), constrained_layout=True)
    for ax, (metric, title) in zip(axes, metrics):
        for i, label in enumerate(labels):
            values = []
            for observed_count in observed_counts:
                matched = [
                    row for row in rows
                    if row["model_label"] == label and int(row["observed_count"]) == observed_count
                ]
                values.append(matched[0][metric] if matched else float("nan"))
            offsets = [pos + (i - (len(labels) - 1) / 2) * width for pos in x]
            ax.bar(offsets, values, width=width, label=label)
        ax.set_title(title)
        ax.set_xlabel("Observed sensors")
        ax.set_xticks(x)
        ax.set_xticklabels([str(v) for v in observed_counts])
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Metric value")
    axes[-1].legend(loc="best", fontsize=8)
    fig.savefig(outdir / "merged_real_sensor_metrics.png", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-roots", nargs="+", required=True, help="格式：name=/path/to/run_root")
    parser.add_argument("--outdir", type=Path, default=Path("runs_zhenshi/real_diffusion_wave/merged_summary"))
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    run_roots = [parse_run_root(item) for item in args.run_roots]
    rows = collect_rows(run_roots)
    if not rows:
        raise ValueError("没有读取到任何完成的 summary 结果。")
    args.outdir.mkdir(parents=True, exist_ok=True)
    write_csv(args.outdir / "merged_summary.csv", rows)
    means = setting_means(rows)
    write_csv(args.outdir / "setting_means.csv", means)
    if not args.no_plot:
        plot_metric(means, args.outdir)
    print(f"merged rows: {len(rows)}")
    print(f"wrote: {args.outdir}")


if __name__ == "__main__":
    main()
