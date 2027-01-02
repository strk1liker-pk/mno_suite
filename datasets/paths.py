"""Resolve explicitly selected simulation inputs without searching for files."""

from pathlib import Path
from string import Formatter


DEFAULT_TEMPLATE = "sample_{ratio}.h5"


def add_data_options(parser):
    parser.add_argument("--data-root", type=Path, help="Exact HDF5 file for a single ratio")
    parser.add_argument("--data-template", default=DEFAULT_TEMPLATE,
                        help="Relative to --data-dir; fields: {ratio}, {label}, {grid_size}")


def sample_path(data_dir, ratio, template=DEFAULT_TEMPLATE, *, data_root=None, grid_size=128):
    if data_root is not None:
        return Path(data_root)
    if not template or any(field not in (None, "ratio", "label", "grid_size")
                           for _, field, _, _ in Formatter().parse(template)):
        raise ValueError("Use {ratio}, {label} or {grid_size} in --data-template")
    path = Path(template.format(ratio=ratio.replace(".", "p"), label=ratio, grid_size=grid_size))
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("--data-template must be relative to --data-dir")
    return Path(data_dir) / path


def ratio_paths(args, ratios):
    ratios = tuple(ratios)
    if not ratios or any(not label.strip() or Path(label).name != label or label in {".", ".."}
                         for label in ratios):
        raise ValueError("Each ratio must be a nonempty label without path components")
    paths = {label: sample_path(args.data_dir, label, args.data_template,
                                data_root=args.data_root, grid_size=args.grid_size)
             for label in ratios}
    if len({p.resolve() for p in paths.values()}) != len(paths):
        raise ValueError("Each ratio needs a distinct file. Use --data-template for multiple ratios.")
    return paths


def require_file(path):
    if path is None or not str(path).strip():
        raise ValueError("Specify --data-root with the path to an HDF5 file")
    path = Path(path)
    if path.is_dir():
        raise IsADirectoryError(f"Expected an HDF5 file, got directory: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Missing input file: {path}")
    return path
