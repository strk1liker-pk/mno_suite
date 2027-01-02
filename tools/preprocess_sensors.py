import argparse
import csv
import json
import math
import statistics
import zipfile
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree as ET


from datasets.real_responses import fresh_output, load_layout, sensor_ids, validate_rows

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


def preprocess_file(path, baseline_rows, layout):
    """Read one release. Affine calibrations map instrument columns to degrees and speed."""
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            header, rows = reader.fieldnames or [], list(reader)
    else:
        header, rows = read_first_sheet(path)
    if len(set(header)) != len(header):
        raise ValueError(f"{path}: duplicate column names")
    try:
        time_key = layout["time_column"]
        columns = {s["id"]: s["column"] for s in layout["sensors"]}
        wind = {key: layout[key] for key in ("wind_direction_deg", "wind_speed")}
        required = [time_key, *columns.values(), *(w["column"] for w in wind.values())]
    except (KeyError, TypeError) as exc:
        raise ValueError("Raw preprocessing requires time_column and sensor/wind columns in --layout") from exc
    if len(set(required)) != len(required) or not set(required).issubset(header):
        raise ValueError(f"{path}: expected distinct input columns {required}")
    if not 0 < baseline_rows < len(rows):
        raise ValueError("Need a nonempty background interval followed by response measurements")

    def numeric(row, key):
        try:
            value = float(row[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path}: invalid reading in {key}") from exc
        if not math.isfinite(value):
            raise ValueError(f"{path}: nonfinite reading in {key}")
        return value

    if layout.get("time_format"):
        dates = [datetime.strptime(str(row[time_key]), layout["time_format"]) for row in rows]
        times = [(d - dates[0]).total_seconds() for d in dates]
    else:
        times = [numeric(row, time_key) for row in rows]
    if any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError(f"{path}: times must increase strictly")
    background = {ch: statistics.fmean(numeric(r, col) for r in rows[:baseline_rows])
                  for ch, col in columns.items()}
    output_rows = []
    for i in range(baseline_rows, len(rows)):
        row = rows[i]
        record = {"experiment_id": path.stem, "time_sec": times[i] - times[0]}
        for key, calibration in wind.items():
            scale = float(calibration.get("scale", 1))
            offset = float(calibration.get("offset", 0))
            if not math.isfinite(scale) or scale == 0 or not math.isfinite(offset):
                raise ValueError(f"Invalid affine calibration for {key}")
            record[key] = numeric(row, calibration["column"]) * scale + offset
        for ch, col in columns.items():
            record[f"gas_{ch}_rel"] = numeric(row, col) - background[ch]
        output_rows.append(record)
    validate_rows(output_rows, sensor_ids(layout))
    dt = [b - a for a, b in zip(times, times[1:])]
    summary = {"experiment_id": path.stem, "rows": len(rows), "duration_sec": times[-1] - times[0],
               "dt_median_sec": statistics.median(dt), "dt_min_sec": min(dt), "dt_max_sec": max(dt)}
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
    parser.add_argument("--data-root", type=Path, required=True, help="One CSV or XLSX per release")
    parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--baseline-rows", type=int, required=True)
    args = parser.parse_args()

    layout = load_layout(args.layout)
    files = sorted(p for p in args.data_root.iterdir() if p.is_file()
                   and p.suffix.lower() in {".xlsx", ".csv"} and not p.name.startswith("~$"))
    if not files:
        raise FileNotFoundError(f"No CSV/XLSX release files in {args.data_root}")
    if len({p.stem for p in files}) != len(files):
        raise ValueError("Supply one file per release with a distinct stem")
    fresh_output(args.outdir)
    all_rows, summaries = [], []
    for number, path in enumerate(files, start=1):
        rows, summary = preprocess_file(path, args.baseline_rows, layout)
        summary["experiment_id"] = f"release_{number:06d}"
        for row in rows:
            row["experiment_id"] = summary["experiment_id"]
        all_rows.extend(rows)
        summaries.append(summary)

    write_csv(args.outdir / "sensor_readings.csv", all_rows)
    write_csv(args.outdir / "release_summary.csv", summaries)
    metadata = {
        "baseline_rows": args.baseline_rows,
        "sensors": sensor_ids(layout),
        "layout": layout,
        "response": "background-corrected response; scale fitted at training time",
    }
    (args.outdir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(all_rows)} rows from {len(files)} experiments to {args.outdir}")


if __name__ == "__main__":
    main()
