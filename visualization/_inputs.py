"""Input and output checks shared by the simulation plots."""

from pathlib import Path


def input_file(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")
    return path


def check_outputs(*paths: Path) -> None:
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Output already exists: {path}. Choose a different --outdir.")


def frame_indices(indices: list[int], length: int) -> list[int]:
    if not indices or any(i < 0 or i >= length for i in indices):
        raise ValueError(f"Expected frame indices in [0, {length - 1}], got {indices}")
    return indices


def load_state(model, checkpoint, device):
    """Restore all parameters, accepting a loaded checkpoint or an explicit path."""
    import torch

    if isinstance(checkpoint, (str, Path)):
        checkpoint = torch.load(input_file(checkpoint), map_location=device, weights_only=True)
    state = checkpoint.get("state_dict", checkpoint)
    model.load_state_dict({key.removeprefix("module."): val for key, val in state.items()}, strict=True)


def model_for_plot(algo, checkpoint, args, dataset, device, **defaults):
    """Build the recorded architecture and check the evaluation protocol before inference."""
    import torch

    from datasets.splits import check_partition
    from train import build_model

    path = input_file(checkpoint)
    blob = torch.load(path, map_location="cpu", weights_only=True)
    check_partition(blob, dataset.data_partition)
    aliases = {"convlstm": "lstm", "mno": "mambano", "u-net": "unet", "resnet_cnn": "resnet",
               "deepoperator": "deeponet"}
    saved = blob.get("algo", algo)
    if aliases.get(saved, saved) != algo:
        raise ValueError(f"{path}: expected {algo}, got {saved}")
    if blob.get("grid_size", args.grid_size) != args.grid_size:
        raise ValueError(f"{path}: checkpoint grid size differs from --grid-size")
    protocol = blob.get("protocol", {})
    for field in ("seq_len", "stride", "c_activation"):
        if field in protocol and protocol[field] != getattr(args, field):
            raise ValueError(f"{path}: expected {field}={protocol[field]}")
    arch = {"embed_dim": 32, "depth": 8, "conv_integration": "dw_sep", "lno_mode": "attn",
            "obs_val_in_dim": 3, **defaults, **blob.get("arch", {})}
    model = build_model(algo, in_ch=4, out_ch=1, grid_size=args.grid_size, arch=arch, device=device)
    load_state(model, blob, device)
    return model.eval(), arch["obs_val_in_dim"]
