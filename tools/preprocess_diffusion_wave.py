import argparse
import csv
import json
import math
import re
import statistics
import zipfile
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree as ET


GAS_CHANNELS = ["1001", "1002", "1003", "1004", "1005", "1023", "1024", "1025", "1006"]
WIND_DIR = "1021"
WIND_SPEED = "1022"
TIME_FORMAT = "%m/%d/%Y %H:%M:%S:%f"
NS = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def col_to_index(cell_ref):
    letters = "".join(ch for ch in cell_ref if ch.isalpha())
    idx = 0
    for ch in letters:
        idx = idx * 26 + ord(ch.upper()) - ord("A") + 1
    return idx - 1


def load_shared_strings(zf):
    path = "xl/sharedStrings.xml"
    if path not in zf.namelist():
        return []
    root = ET.fromstring(zf.read(path))
    values = []
    for si in root.findall("a:si", NS):
        texts = [node.text or "" for node in si.findall(".//a:t", NS)]
        values.append("".join(texts))
    return values


def cell_value(cell, shared_strings):
    cell_type = cell.attrib.get("t")
    if cell_type == "inlineStr":
        texts = [node.text or "" for node in cell.findall(".//a:t", NS)]
        return "".join(texts)
    value_node = cell.find("a:v", NS)
    if value_node is None:
        return ""
    raw = value_node.text or ""
    if cell_type == "s":
        return shared_strings[int(raw)]
    if cell_type == "str":
        return raw
    try:
        number = float(raw)
    except ValueError:
        return raw
    if math.isfinite(number) and number.is_integer():
        return int(number)
    return number


def read_first_sheet(path):
    with zipfile.ZipFile(path) as zf:
        shared_strings = load_shared_strings(zf)
        sheet_path = "xl/worksheets/sheet1.xml"
        root = ET.fromstring(zf.read(sheet_path))
    rows = []
    for row in root.findall(".//a:sheetData/a:row", NS):
        values = {}
        max_idx = -1
        for cell in row.findall("a:c", NS):
            idx = col_to_index(cell.attrib["r"])
            values[idx] = cell_value(cell, shared_strings)
            max_idx = max(max_idx, idx)
        rows.append([values.get(i, "") for i in range(max_idx + 1)])
    if not rows:
        return [], []
    header = [str(v) for v in rows[0]]
    data = []
    for row in rows[1:]:
        padded = row + [""] * (len(header) - len(row))
        data.append(dict(zip(header, padded[: len(header)])))
    return header, data


def to_float(value):
    if value == "" or value is None:
        return float("nan")
    return float(value)


def mean(values):
    clean = [v for v in values if math.isfinite(v)]
    return statistics.fmean(clean) if clean else math.nan


def make_experiment_id(file_name):
    return file_name.split("_Scans", 1)[0]


def expected_rows_from_name(file_name):
    match = re.search(r"--(\d+)s\.xlsx$", file_name)
    return int(match.group(1)) if match else None


def preprocess_file(path, baseline_rows):
    header, rows = read_first_sheet(path)
    required = ["Scan", "Time"] + [f"{ch} (VDC)" for ch in GAS_CHANNELS + [WIND_DIR, WIND_SPEED]]
    missing = [name for name in required if name not in header]
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")

    experiment_id = make_experiment_id(path.name)
    expected = expected_rows_from_name(path.name)
    times = [datetime.strptime(str(row["Time"]), TIME_FORMAT) for row in rows]
    if not 0 < baseline_rows < len(rows):
        raise ValueError("Need a nonempty background interval followed by response measurements")
    if any(a > b for a, b in zip(times, times[1:])):
        raise ValueError("Measurements must be in time order")
    t0 = times[0]

    raw_by_channel = {}
    for ch in GAS_CHANNELS:
        raw_by_channel[ch] = [to_float(row[f"{ch} (VDC)"]) for row in rows]

    baselines = {}
    for ch, values in raw_by_channel.items():
        base_values = values[:baseline_rows]
        baselines[ch] = mean(base_values)
        if not math.isfinite(baselines[ch]):
            raise ValueError(f"Missing background for channel {ch}")

    wind_dir_values = [to_float(row[f"{WIND_DIR} (VDC)"]) for row in rows]
    wind_speed_values = [to_float(row[f"{WIND_SPEED} (VDC)"]) for row in rows]
    quality = []
    if expected is not None and expected != len(rows):
        quality.append("row_count_mismatch")
    if max(wind_speed_values) > 5.0 and max(wind_dir_values) < 1.0:
        quality.append("wind_channel_review")
    quality_flag = ";".join(quality) if quality else "ok"

    output_rows = []
    for idx in range(baseline_rows, len(rows)):
        row = rows[idx]
        record = {
            "experiment_id": experiment_id,
            "scan": int(row["Scan"]),
            "time_sec": round((times[idx] - t0).total_seconds(), 6),
            "wind_dir_1021_vdc": wind_dir_values[idx],
            "wind_speed_1022_vdc": wind_speed_values[idx],
            "quality_flag": quality_flag,
            "baseline_rows": baseline_rows,
        }
        for ch in GAS_CHANNELS:
            raw = raw_by_channel[ch][idx]
            rel = raw - baselines[ch]
            record[f"gas_{ch}_rel"] = rel
        output_rows.append(record)

    dt_values = [
        (times[i] - times[i - 1]).total_seconds()
        for i in range(1, len(times))
    ]
    summary = {
        "experiment_id": experiment_id,
        "rows": len(rows),
        "expected_rows_from_name": expected,
        "duration_sec": round((times[-1] - times[0]).total_seconds(), 6),
        "dt_median_sec": round(statistics.median(dt_values), 6) if dt_values else 0.0,
        "dt_min_sec": round(min(dt_values), 6) if dt_values else 0.0,
        "dt_max_sec": round(max(dt_values), 6) if dt_values else 0.0,
        "quality_flag": quality_flag,
        "wind_dir_1021_min": min(wind_dir_values),
        "wind_dir_1021_max": max(wind_dir_values),
        "wind_speed_1022_min": min(wind_speed_values),
        "wind_speed_1022_max": max(wind_speed_values),
    }
    return output_rows, summary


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
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, default=Path("outputs/real_diffusion_wave"))
    parser.add_argument("--baseline-rows", type=int, default=30)
    args = parser.parse_args()

    data_dir = args.data_dir
    files = sorted(p for p in data_dir.glob("*.xlsx") if not p.name.startswith("~$"))
    if not files:
        raise FileNotFoundError(f"No raw experiment xlsx files found in {data_dir}")

    all_rows = []
    summaries = []
    ids = [make_experiment_id(path.name) for path in files]
    if len(set(ids)) != len(ids):
        raise ValueError("Multiple files map to the same release; supply one file per release")
    for number, path in enumerate(files, start=1):
        rows, summary = preprocess_file(path, args.baseline_rows)
        summary["experiment_id"] = f"release_{number:06d}"
        for row in rows:
            row["experiment_id"] = summary["experiment_id"]
        all_rows.extend(rows)
        summaries.append(summary)

    write_csv(args.outdir / "diffusion_wave_processed_wide.csv", all_rows)
    write_csv(args.outdir / "diffusion_wave_experiment_summary.csv", summaries)
    metadata = {
        "baseline_rows": args.baseline_rows,
        "gas_channels": GAS_CHANNELS,
        "wind_dir_channel": WIND_DIR,
        "wind_speed_channel": WIND_SPEED,
        "response": "background-corrected voltage; scale fitted at training time",
    }
    (args.outdir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(all_rows)} rows from {len(files)} experiments to {args.outdir}")


if __name__ == "__main__":
    main()
