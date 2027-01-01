import os
import h5py
import numpy as np
import torch

from torch.utils.data import DataLoader, Dataset

from datasets.splits import partition_samples, sample_keys, split_policy as configured_policy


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
        s=256,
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

        self.data_root = os.fspath(data_root) if data_root else os.getenv("DATA_ROOT")
        self.h5_hint = os.getenv("DATA_H5_HINT", None)

        self.file_data = self._resolve_data_path()

        if not os.path.exists(self.file_data):
            raise FileNotFoundError(
                f"GasDataset cannot find data file: {self.file_data}"
            )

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
                if "full_concentration" not in group:
                    raise ValueError(f"{group.name} has no full_concentration sequence")
                length = group["full_concentration"].shape[0]
                if length == 0:
                    raise ValueError(f"Empty sequence: {group.name}")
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

    def _resolve_data_path(self) -> str:
        if self.data_root and self.data_root.endswith((".h5", ".hdf5")):
            return self.data_root
        root_dir = self.data_root or os.getcwd()
        if self.h5_hint and os.path.isfile(self.h5_hint):
            if not self.data_root or os.path.samefile(os.path.dirname(os.path.abspath(self.h5_hint)), root_dir):
                return self.h5_hint

        candidates = []

        if self.s >= 256:
            candidates.extend(["gas_data_2.h5", "gas_data_256.h5"])

        else:
            candidates.extend(["gas_data_small.h5", "gas_data_128.h5"])

        candidates.extend(
            [
                f"gas_data_{self.s}.h5",
                "gas_data.h5",
                "gas_data_small.h5",
                "gas_data_2.h5",
            ]
        )

        for nm in candidates:

            path = os.path.join(root_dir, nm)

            if os.path.exists(path):
                return path

        return os.path.join(root_dir, candidates[0])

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

        return conc_seq, pos, val_seq, wu, wv, src_mask

    def get_grid(self):

        x_grid = to_torch_array(self.reader["grid_X"][:]).unsqueeze(-1)
        y_grid = to_torch_array(self.reader["grid_Y"][:]).unsqueeze(-1)

        grid = torch.cat((x_grid, y_grid), -1)

        return grid


def build_loaders(batch_size: int, training_samples: int, grid_size: int, n_fourier: int = 0,
                  data_root: str | None = None, num_workers: int = 4, stride: int = 1, seq_len: int = 8):
    """Use the same split policy for the backbone, prior, ablations and evaluation."""
    path = os.path.abspath(data_root or os.getenv("DATA_ROOT") or "data")
    if os.path.isdir(path):
        path = os.path.join(path, "gas_data_2.h5" if grid_size >= 256 else "gas_data_small.h5")
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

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

    """
    智能 Collate 函数：
    自动识别是时序数据 (6 元组) 还是静态数据 (5 元组)
    """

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

        # 保持旧版逻辑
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
