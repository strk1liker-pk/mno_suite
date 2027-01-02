import argparse
import csv
import math
import statistics
from pathlib import Path


from datasets.real_responses import (
    fit_response_scale, fresh_output, load_layout, normalize_responses, sensor_ids, validate_rows,
)


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def finite_pairs(y_true, y_pred):
    out = []
    for a, b in zip(y_true, y_pred):
        if math.isfinite(a) and math.isfinite(b):
            out.append((a, b))
    return out


def mae(y_true, y_pred):
    pairs = finite_pairs(y_true, y_pred)
    return statistics.fmean(abs(a - b) for a, b in pairs) if pairs else float("nan")


def rmse(y_true, y_pred):
    pairs = finite_pairs(y_true, y_pred)
    return math.sqrt(statistics.fmean((a - b) ** 2 for a, b in pairs)) if pairs else float("nan")


def pearson(y_true, y_pred):
    pairs = finite_pairs(y_true, y_pred)
    if len(pairs) < 2:
        return float("nan")
    xs = [a for a, _ in pairs]
    ys = [b for _, b in pairs]
    mx = statistics.fmean(xs)
    my = statistics.fmean(ys)
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 1e-20 or vy <= 1e-20:
        return float("nan")
    return sum((x - mx) * (y - my) for x, y in pairs) / math.sqrt(vx * vy)


def peak_metrics(time_sec, y_true, y_pred):
    pairs = [(t, a, b) for t, a, b in zip(time_sec, y_true, y_pred) if math.isfinite(a) and math.isfinite(b)]
    if not pairs:
        return float("nan"), float("nan")
    t_true, peak_true, _ = max(pairs, key=lambda item: item[1])
    t_pred, _, peak_pred = max(pairs, key=lambda item: item[2])
    return abs(t_pred - t_true), abs(peak_pred - peak_true)


def solve_linear_system(a, b):
    n = len(b)
    aug = [row[:] + [b_i] for row, b_i in zip(a, b)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            continue
        aug[col], aug[pivot] = aug[pivot], aug[col]
        div = aug[col][col]
        aug[col] = [v / div for v in aug[col]]
        for row in range(n):
            if row == col:
                continue
            factor = aug[row][col]
            if factor:
                aug[row] = [v - factor * p for v, p in zip(aug[row], aug[col])]
    return [aug[i][-1] for i in range(n)]


def fit_ridge(x_rows, y_values, alpha):
    if not x_rows:
        raise ValueError("empty training data")
    p = len(x_rows[0])
    xtx = [[0.0 for _ in range(p)] for _ in range(p)]
    xty = [0.0 for _ in range(p)]
    for x, y in zip(x_rows, y_values):
        for i in range(p):
            xty[i] += x[i] * y
            for j in range(p):
                xtx[i][j] += x[i] * x[j]
    for i in range(1, p):
        xtx[i][i] += alpha
    return solve_linear_system(xtx, xty)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def standardizer(x_rows):
    cols = list(zip(*x_rows))
    means = [0.0]
    stds = [1.0]
    for col in cols[1:]:
        m = statistics.fmean(col)
        var = statistics.fmean((v - m) ** 2 for v in col)
        means.append(m)
        stds.append(math.sqrt(var) if var > 1e-20 else 1.0)
    return means, stds


def apply_standardizer(x_rows, means, stds):
    out = []
    for row in x_rows:
        out.append([row[0]] + [(v - m) / s for v, m, s in zip(row[1:], means[1:], stds[1:])])
    return out


def build_feature(row, observed_sensors, target_sensor):
    values = [1.0]
    for sensor in observed_sensors:
        values.append(to_float(row[f"gas_{sensor}_norm"]))
    values.append(to_float(row["wind_direction_deg"]))
    values.append(to_float(row["wind_speed"]))
    values.append(to_float(row["time_sec"]) / 1000.0)
    return values


def mean_observed_prediction(row, observed_sensors):
    values = [to_float(row[f"gas_{sensor}_norm"]) for sensor in observed_sensors]
    values = [v for v in values if math.isfinite(v)]
    return statistics.fmean(values) if values else float("nan")


def select_observed_sensors(target, observed_count, sensors):
    candidates = [s for s in sensors if s != target]
    if observed_count >= len(candidates):
        return candidates
    return candidates[:observed_count]


def evaluate_case(rows, test_experiment, target_sensor, observed_count, alpha, methods, sensors):
    observed = select_observed_sensors(target_sensor, observed_count, sensors)
    train_rows = [r for r in rows if r["experiment_id"] != test_experiment]
    test_rows = [r for r in rows if r["experiment_id"] == test_experiment]

    x_test = [build_feature(row, observed, target_sensor) for row in test_rows]
    y_true = [to_float(row[f"gas_{target_sensor}_norm"]) for row in test_rows]
    time_sec = [to_float(row["time_sec"]) for row in test_rows]

    predictions = []
    n_train_rows = 0
    if "observed_mean" in methods:
        predictions.append(("observed_mean", [mean_observed_prediction(row, observed) for row in test_rows]))
    if "ridge_cross_experiment" in methods:
        x_train = []
        y_train = []
        for row in train_rows:
            y = to_float(row[f"gas_{target_sensor}_norm"])
            x = build_feature(row, observed, target_sensor)
            if math.isfinite(y) and all(math.isfinite(v) for v in x):
                x_train.append(x)
                y_train.append(y)
        n_train_rows = len(x_train)
        means, stds = standardizer(x_train)
        coef = fit_ridge(apply_standardizer(x_train, means, stds), y_train, alpha)
        predictions.append(("ridge_cross_experiment", [dot(coef, x) for x in apply_standardizer(x_test, means, stds)]))
    out = []
    for method, pred in predictions:
        peak_time_error, peak_value_error = peak_metrics(time_sec, y_true, pred)
        out.append({
            "test_experiment": test_experiment,
            "target_sensor": target_sensor,
            "observed_count": observed_count,
            "observed_sensors": "|".join(observed),
            "method": method,
            "mae": mae(y_true, pred),
            "rmse": rmse(y_true, pred),
            "pearson": pearson(y_true, pred),
            "peak_time_error_sec": peak_time_error,
            "peak_value_error": peak_value_error,
            "n_test_rows": len(test_rows),
            "n_train_rows": n_train_rows,
        })
    return out


def summarize(case_rows):
    groups = {}
    for row in case_rows:
        key = (row["observed_count"], row["method"])
        groups.setdefault(key, []).append(row)
    out = []
    for (observed_count, method), rows in sorted(groups.items()):
        item = {"observed_count": observed_count, "method": method, "cases": len(rows)}
        for metric in ["mae", "rmse", "pearson", "peak_time_error_sec", "peak_value_error"]:
            values = [to_float(row[metric]) for row in rows]
            values = [v for v in values if math.isfinite(v)]
            item[f"mean_{metric}"] = statistics.fmean(values) if values else float("nan")
            item[f"median_{metric}"] = statistics.median(values) if values else float("nan")
        out.append(item)
    return out


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "--data-root", type=Path, required=True)
    parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, default=Path("runs/real_sensors/ridge"))
    parser.add_argument("--observed-counts", type=int, nargs="+", required=True)
    parser.add_argument("--methods", nargs="+", default=["observed_mean", "ridge_cross_experiment"],
                        choices=["observed_mean", "ridge_cross_experiment"])
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    args = parser.parse_args()

    sensors = sensor_ids(load_layout(args.layout))
    rows = read_csv(args.input)
    validate_rows(rows, sensors)
    rows.sort(key=lambda r: (r["experiment_id"], float(r["time_sec"])))
    if any(not 0 < n < len(sensors) for n in args.observed_counts):
        raise ValueError("Each setting must include observed and held-out sensors")
    fresh_output(args.outdir)
    experiments = sorted({row["experiment_id"] for row in rows})
    case_rows = []
    for experiment in experiments:
        scale = fit_response_scale((row for row in rows if row["experiment_id"] != experiment), sensors)
        normalize_responses(rows, scale, sensors)
        for observed_count in args.observed_counts:
            for target in sensors:
                case_rows.extend(evaluate_case(rows, experiment, target, observed_count,
                                               args.ridge_alpha, set(args.methods), sensors))

    summary_rows = summarize(case_rows)
    write_csv(args.outdir / "holdout_case_metrics.csv", case_rows)
    write_csv(args.outdir / "holdout_summary_metrics.csv", summary_rows)
    print(f"Wrote {len(case_rows)} case metrics and {len(summary_rows)} summary rows to {args.outdir}")


if __name__ == "__main__":
    main()
