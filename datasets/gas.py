import h5py
import numpy as np
import torch

from torch.utils.data import DataLoader, Dataset

from datasets.paths import require_file
from datasets.splits import partition_samples, sample_keys, split_policy as configured_policy


def validate_record(group, grid_size):
    keys = ("full_concentration", "sparse_coords", "sparse_values", "wind_u", "wind_v", "source_mask")
    for key in keys:
        if key not in group or not isinstance(group[key], h5py.Dataset):
            raise ValueError(f"{group.name}: missing dataset {key}")
        if group[key].dtype.kind not in "biuf":
            raise ValueError(f"{group.name}/{key}: expected numeric values")
    shape = group["full_concentration"].shape
    if len(shape) != 3 or min(shape) < 1 or shape[1] != shape[2]:
        raise ValueError(f"{group.name}: expected full_concentration [T, H, H], got {shape}")
    length, size, _ = shape
    if grid_size is not None and grid_size != size:
        raise ValueError(f"{group.name}: --grid-size={grid_size} but data grid is {size}")
    coords = group["sparse_coords"][:]
    if (coords.ndim != 2 or coords.shape[1] != 2 or len(coords) == 0
            or not np.isfinite(coords).all() or (coords < 0).any() or (coords >= size).any()
            or not np.equal(coords, np.floor(coords)).all()):
        raise ValueError(f"{group.name}: sparse_coords must contain valid integer (x, y) grid indices")
    expected = {"sparse_values": (length, len(coords), 1), "wind_u": (length,),
                "wind_v": (length,), "source_mask": (size, size)}
    for key, dims in expected.items():
        if group[key].shape != dims:
            raise ValueError(f"{group.name}/{key}: expected {dims}, got {group[key].shape}")
    return length, size


def to_torch_array(value, dtype=np.float32, torch_dtype=torch.float32):
    array = np.asarray(value, dtype=dtype).copy()
    try:
        return torch.from_numpy(array)
    except (TypeError, RuntimeError):
        return torch.tensor(array.tolist(), dtype=torch_dtype)


class GasDataset(Dataset):

    def __init__(
        self,
        which="training",
        nf=0,
        training_samples: int = 0,
        s=None,
        in_dist: bool = True,
        data_root: str | None = None,
        return_sequence: bool = False,
        seq_len: int = 10,
        window_stride: int = 1,
        split_policy: str | None = None,
    ):
        """Index gas sequences by source record and local time offset."""
        if window_stride <= 0 or seq_len <= 0:
            raise ValueError("window_stride and seq_len must be positive")

        self.s = s
        self.in_dist = in_dist

        self.return_sequence = return_sequence
        self.seq_len = seq_len
        self.window_stride = window_stride

        self.data_root = self.file_data = str(require_file(data_root).resolve())
        self.reader = h5py.File(self.file_data, "r")
        try:
            self.sample_keys = sample_keys(self.reader)
            policy = split_policy if split_policy is not None else configured_policy()
            parts, self.data_partition = partition_samples(
                self.reader, self.sample_keys, policy, training_samples
            )
            if which not in parts:
                raise ValueError(f"Unknown split: {which}")
            self.sample_ids = parts[which]
            self.N_max = len(self.sample_keys)
            self.start = self.sample_ids[0] if self.sample_ids else None
            self.N_Fourier_F = nf
            self.index_table = []
            for idx in self.sample_ids:
                group = self.reader[self.sample_keys[idx]]
                length, self.s = validate_record(group, self.s)
                if return_sequence and length < seq_len:
                    raise ValueError(f"{group.name}: expected at least {seq_len} frames, found {length}")
                stop = length - seq_len + 1 if return_sequence else length
                self.index_table.extend((idx, t) for t in range(0, stop, window_stride))
        except Exception:
            self.reader.close()
            raise
        self.length = len(self.index_table)
        print(f"[{which}] policy={policy} records={len(self.sample_ids)} "
              f"windows={self.length} stride={self.window_stride}")


    def window_identity(self, index):
        source_id, offset = self.index_table[index]
        key = self.sample_keys[source_id]
        attrs = self.reader[key].attrs
        run = attrs.get("les_run_id", "")
        if isinstance(run, bytes):
            run = run.decode("utf-8")
        run = str(run).strip()
        if run.lower() in {"none", "null", "na", "nan", "unknown"}:
            run = ""
        start = attrs.get("frame_start")
        return {"record": key, "offset": offset, "les_run_id": run,
                "frame_start": "" if start is None else int(start) + offset}

    def __getstate__(self):
        # Spawned DataLoader workers must open their own HDF5 handles.
        state = vars(self).copy()
        state.pop("reader")
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.reader = h5py.File(self.file_data, "r")

    def __len__(self):
        return self.length

    def __getitem__(self, index):

        idx_val, t_start = self.index_table[index]
        grp = self.reader[self.sample_keys[idx_val]]
        length = grp["full_concentration"].shape[0]
        t_end = min(t_start + self.seq_len, length) if self.return_sequence else t_start + 1

        conc_seq = to_torch_array(
            grp["full_concentration"][t_start:t_end]
        ).unsqueeze(1).float()

        val_seq = to_torch_array(
            grp["sparse_values"][t_start:t_end]
        ).float()

        pos = to_torch_array(grp["sparse_coords"][:]).float()

        wu = to_torch_array(grp["wind_u"][t_start:t_end]).float()
        wv = to_torch_array(grp["wind_v"][t_start:t_end]).float()

        src_mask = to_torch_array(
            grp["source_mask"][:]
        ).unsqueeze(0).float()

        data = (conc_seq, pos, val_seq, wu, wv, src_mask)
        if any(not torch.isfinite(v).all() for v in data):
            raise ValueError(f"{grp.name}: nonfinite values in window starting at {t_start}")
        return data

    def get_grid(self):

        x_grid = to_torch_array(self.reader["grid_X"][:]).unsqueeze(-1)
        y_grid = to_torch_array(self.reader["grid_Y"][:]).unsqueeze(-1)

        grid = torch.cat((x_grid, y_grid), -1)

        return grid


def build_loaders(batch_size: int, training_samples: int, grid_size: int, n_fourier: int = 0,
                  data_root: str | None = None, num_workers: int = 4, stride: int = 1, seq_len: int = 8):
    """Use the same split policy for the backbone, prior, ablations and evaluation."""
    path = require_file(data_root)

    options = dict(
        nf=n_fourier, training_samples=training_samples, s=grid_size, data_root=path,
        return_sequence=True, seq_len=seq_len, window_stride=stride,
    )
    workers = max(0, num_workers)
    common = dict(batch_size=batch_size, num_workers=workers, pin_memory=torch.cuda.is_available(),
                  collate_fn=collate_gas)
    if workers:
        common.update(persistent_workers=True, prefetch_factor=2)
    loaders = []
    for split in ("training", "validation", "test"):
        dataset = GasDataset(which=split, **options)
        loaders.append(DataLoader(dataset, shuffle=split == "training", **common))
    return tuple(loaders)


def collate_gas(batch):

    """Pad observations and retain the validity mask for each window."""

    if len(batch[0]) == 6:

        conc_seq_list, pos_list, val_seq_list, wu_list, wv_list, src_mask_list = zip(*batch)

        B = len(batch)

        conc_seq = torch.stack(conc_seq_list, dim=0)
        wu = torch.stack(wu_list, dim=0)
        wv = torch.stack(wv_list, dim=0)
        src_mask = torch.stack(src_mask_list, dim=0)

        Ns = [p.shape[0] for p in pos_list]
        maxN = max(Ns)

        T = conc_seq.shape[1]

        pos_pad = torch.zeros(B, maxN, 2)
        val_pad = torch.zeros(B, T, maxN, 1)
        obs_mask = torch.zeros(B, maxN, dtype=torch.bool)

        for i, (p, v) in enumerate(zip(pos_list, val_seq_list)):

            n = p.shape[0]

            pos_pad[i, :n] = p
            val_pad[i, :, :n] = v

            obs_mask[i, :n] = True

        return conc_seq, pos_pad, val_pad, wu, wv, src_mask, obs_mask

    else:

        x_list, y_list, pos_list, val_list, mask_like_list = zip(*batch)

        def to_tensor(t):

            if isinstance(t, torch.Tensor):
                return t

            if isinstance(t, np.ndarray):
                return to_torch_array(t)

            return torch.as_tensor(t)

        x = torch.stack([to_tensor(t).float() for t in x_list], dim=0)
        y = torch.stack([to_tensor(t).float() for t in y_list], dim=0)

        pos_list = [to_tensor(p).float() for p in pos_list]

        val_list_fixed = []

        for v in val_list:

            v = to_tensor(v).float()

            if v.dim() == 1:
                v = v.unsqueeze(-1)

            val_list_fixed.append(v)

        val_list = val_list_fixed

        Ns = [p.shape[0] for p in pos_list]

        maxN = max(Ns)
        B = len(batch)

        pos_pad = torch.zeros(B, maxN, 2)
        val_feat_dim = val_list[0].shape[1]

        val_pad = torch.zeros(B, maxN, val_feat_dim)
        obs_mask = torch.zeros(B, maxN, dtype=torch.bool)

        for i, (p, v) in enumerate(zip(pos_list, val_list)):

            n = p.shape[0]

            pos_pad[i, :n] = p
            val_pad[i, :n] = v

            obs_mask[i, :n] = True

        return x, y, pos_pad, val_pad, obs_mask
