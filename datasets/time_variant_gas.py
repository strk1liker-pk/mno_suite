"""Static mean-field targets with time-varying sparse probe observations."""

import h5py
import torch
from torch.utils.data import Dataset


class TimeVariantGasDataset(Dataset):
    def __init__(self, data_root, mode="train", time_steps_per_sample=50):
        self.h5_path = data_root
        self.mode = mode
        if mode not in {"train", "val", "test"} or time_steps_per_sample < 1:
            raise ValueError("Expected train, val or test and a positive sample count")
        self.time_steps_to_sample = time_steps_per_sample
        with h5py.File(self.h5_path, "r") as f:
            n, channels, height, width = f["static_mean_fields"].shape
            probes = f["dynamic_probes"]
            self.total_time_steps = probes.shape[1]
            self.probe_pos = torch.as_tensor(f["probe_pos"][:], dtype=torch.float32)
            if (channels != 3 or not self.total_time_steps or probes.shape[0] != n
                    or probes.shape[2:] != (len(self.probe_pos), 3)
                    or self.probe_pos.shape != (len(self.probe_pos), 2)
                    or not torch.isfinite(self.probe_pos).all() or self.probe_pos.abs().gt(1).any()):
                raise ValueError("Expected C,U,V channels and finite (x,y) probes in [-1, 1]")
            grid = ((self.probe_pos + 1) * torch.tensor([width - 1, height - 1]) / 2).round().long()
            self.pixels = grid[:, 1] * width + grid[:, 0]
            if not 0 < self.pixels.unique().numel() < height * width:
                raise ValueError("Expected a nonempty, sparse set of probe sites")
            if any(k not in f or f[k].shape != (n,) for k in ("split", "les_run_id")):
                raise ValueError("Provide split and les_run_id for each static field")
            owners = {}
            self.indices = []
            for i, (part, run) in enumerate(zip(f["split"].asstr()[:], f["les_run_id"].asstr()[:])):
                part, run = part.strip(), run.strip()
                if part not in {"train", "val", "test"} or not run or owners.setdefault(run, part) != part:
                    raise ValueError(f"Invalid or overlapping run assignment at sample {i}")
                if part == mode:
                    self.indices.append(i)
            if not self.indices:
                raise ValueError(f"Empty partition: {mode}")

    def __len__(self):
        return len(self.indices) * self.time_steps_to_sample

    def __getitem__(self, idx):
        sample, offset = divmod(idx, self.time_steps_to_sample)
        sample_idx = self.indices[sample]
        if self.mode == "train":
            t_idx = int(torch.randint(self.total_time_steps, (1,)))
        else:
            t_idx = offset * self.total_time_steps // self.time_steps_to_sample
        with h5py.File(self.h5_path, "r") as f:
            fields = torch.as_tensor(f["static_mean_fields"][sample_idx], dtype=torch.float32)
            obs = torch.as_tensor(f["dynamic_probes"][sample_idx, t_idx], dtype=torch.float32)
        if not torch.isfinite(obs).all() or not torch.isfinite(fields).all():
            raise ValueError(f"Nonfinite field or probe at sample {sample_idx}")
        # Average colocated probe readings for the input grid. The static field is the target.
        count = torch.bincount(self.pixels, minlength=fields[0].numel())
        total = fields.new_zeros(count.shape).scatter_add_(0, self.pixels, obs[:, 0])
        sparse = (total / count.clamp_min(1)).view_as(fields[0])
        mask = count.gt(0).float().view_as(sparse)
        inputs = torch.stack((mask, sparse, fields[1], fields[2]))
        time = torch.tensor([t_idx / self.total_time_steps], dtype=torch.float32)
        return inputs, fields[:1], self.probe_pos, obs, torch.ones(len(obs)), time

def collate_time_variant(batch):
    x = torch.stack([b[0] for b in batch])
    y = torch.stack([b[1] for b in batch])
    pos = torch.stack([b[2] for b in batch])
    val = torch.stack([b[3] for b in batch])
    mask = torch.stack([b[4] for b in batch])
    t = torch.stack([b[5] for b in batch])
    return x, y, pos, val, mask, t
