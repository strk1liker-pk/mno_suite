import argparse
import csv
import json
import math
import random
from pathlib import Path

import h5py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from datasets.splits import partition_samples, sample_keys, split_policy


def seed_all(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_h5_tensor(dataset, dtype=torch.float32) -> torch.Tensor:
    value = dataset[:]
    try:
        return torch.from_numpy(value).to(dtype=dtype)
    except (TypeError, RuntimeError):
        return torch.tensor(value.tolist(), dtype=dtype)


class TimeMeanGasDataset(Dataset):
    def __init__(self, h5_path: Path, split: str, max_samples: int = 0):
        self.h5_path = Path(h5_path)
        if not self.h5_path.exists():
            raise FileNotFoundError(f"Missing HDF5 file: {self.h5_path}")
        with h5py.File(self.h5_path, "r") as f:
            names = sample_keys(f)
            partitions, self.data_partition = partition_samples(f, names, split_policy())
            subset = {"train": "training", "val": "validation", "test": "test"}[split]
            keys = [names[idx] for idx in partitions[subset]]
        if max_samples and max_samples > 0:
            keys = keys[:max_samples]
        if not keys:
            raise ValueError(f"{split} split has no samples")
        self.keys = keys
        self.reader = None

    def __len__(self):
        return len(self.keys)

    def _ensure_reader(self):
        if self.reader is None:
            self.reader = h5py.File(self.h5_path, "r")

    def __getitem__(self, index):
        self._ensure_reader()
        key = self.keys[index]
        group = self.reader[key]
        full = read_h5_tensor(group["full_concentration"]).float()
        if full.dim() != 3:
            raise ValueError(f"{key}/full_concentration expected [T,H,W], got {tuple(full.shape)}")
        field = full.mean(dim=0, keepdim=True)
        src_mask = read_h5_tensor(group["source_mask"]).float()
        if src_mask.dim() == 2:
            src_mask = src_mask.unsqueeze(0)
        wind_u = read_h5_tensor(group["wind_u"]).float().mean().view(1)
        wind_v = read_h5_tensor(group["wind_v"]).float().mean().view(1)
        return {
            "field": field,
            "src_mask": src_mask[:1],
            "wind": torch.cat([wind_u, wind_v], dim=0),
            "sample_key": key,
        }


class TimeMeanReconstructor(nn.Module):
    def __init__(self, in_channels: int = 4, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 5, padding=2),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, 2, 1),
        )

    def forward(self, obs_mask, obs_value, wind):
        b, _, h, w = obs_mask.shape
        wind_grid = wind.view(b, 2, 1, 1).expand(-1, -1, h, w)
        x = torch.cat([obs_mask, obs_value, wind_grid], dim=1)
        out = self.net(x)
        pred_field = out[:, :1]
        pred_source_logits = out[:, 1:2]
        return pred_field, pred_source_logits


class ActiveSamplingPolicy(nn.Module):
    def __init__(self, in_channels: int = 6, hidden: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 5, padding=2),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.GELU(),
        )
        self.actor_head = nn.Conv2d(hidden, 1, 1)
        self.value_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs_mask, obs_value, pred_field, step_ratio, wind):
        b, _, h, w = obs_mask.shape
        wind_grid = wind.view(b, 2, 1, 1).expand(-1, -1, h, w)
        if torch.is_tensor(step_ratio):
            step_grid = step_ratio.view(b, 1, 1, 1).expand(-1, 1, h, w).to(device=obs_mask.device, dtype=obs_mask.dtype)
        else:
            step_grid = torch.full_like(obs_mask, float(step_ratio))
        x = torch.cat([obs_mask, obs_value, pred_field.detach(), step_grid, wind_grid], dim=1)
        h_feat = self.encoder(x)
        logits = self.actor_head(h_feat).flatten(1)
        value = self.value_head(h_feat).squeeze(-1)
        return logits, value


def make_random_observations(field, count: int, generator=None):
    b, _, h, w = field.shape
    obs_mask = torch.zeros_like(field)
    obs_value = torch.zeros_like(field)
    for i in range(b):
        indices = torch.randperm(h * w, device=field.device, generator=generator)[:count]
        ys = indices // w
        xs = indices % w
        obs_mask[i, 0, ys, xs] = 1.0
        obs_value[i, 0, ys, xs] = field[i, 0, ys, xs]
    return obs_mask, obs_value


def add_actions_to_observation(field, obs_mask, obs_value, actions):
    b, _, h, w = field.shape
    ys = actions // w
    xs = actions % w
    obs_mask = obs_mask.clone()
    obs_value = obs_value.clone()
    obs_mask[torch.arange(b, device=field.device), 0, ys, xs] = 1.0
    obs_value[torch.arange(b, device=field.device), 0, ys, xs] = field[torch.arange(b, device=field.device), 0, ys, xs]
    return obs_mask, obs_value


def source_distance(pred_source_logits, source_mask):
    b, _, h, w = pred_source_logits.shape
    pred_idx = torch.argmax(pred_source_logits.reshape(b, -1), dim=1)
    true_idx = torch.argmax(source_mask.reshape(b, -1), dim=1)
    pred_y = pred_idx // w
    pred_x = pred_idx % w
    true_y = true_idx // w
    true_x = true_idx % w
    return torch.sqrt((pred_x - true_x).float() ** 2 + (pred_y - true_y).float() ** 2)


def field_rmse(pred_field, target_field):
    return torch.sqrt(torch.mean((pred_field - target_field) ** 2, dim=(1, 2, 3)).clamp_min(1e-12))


def source_classification_loss(source_logits, src_mask):
    batch_size = source_logits.shape[0]
    target_index = torch.argmax(src_mask.reshape(batch_size, -1), dim=1)
    return F.cross_entropy(source_logits.reshape(batch_size, -1), target_index)


def pretrain_reconstructor(args, reconstructor, train_loader, val_loader, device):
    optimizer = torch.optim.AdamW(reconstructor.parameters(), lr=args.recon_lr, weight_decay=args.weight_decay)
    best_val = float("inf")
    best_state = None
    history = []
    for epoch in range(1, args.pretrain_epochs + 1):
        reconstructor.train()
        losses = []
        iterator = tqdm(
            train_loader,
            desc=f"Reconstructor pretraining {epoch}/{args.pretrain_epochs}",
            dynamic_ncols=True,
            leave=False,
            disable=args.disable_progress,
        )
        for batch in iterator:
            field = batch["field"].to(device)
            src_mask = batch["src_mask"].to(device)
            wind = batch["wind"].to(device)
            obs_count = random.randint(args.init_points, args.init_points + args.budget)
            obs_mask, obs_value = make_random_observations(field, obs_count)
            pred_field, pred_src = reconstructor(obs_mask, obs_value, wind)
            loss = (
                F.l1_loss(pred_field, field)
                + args.source_loss_weight * source_classification_loss(pred_src, src_mask)
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(reconstructor.parameters(), args.grad_clip)
            optimizer.step()
            losses.append(loss.item())
            iterator.set_postfix(loss=f"{sum(losses) / len(losses):.5f}")
        val_rmse = evaluate_reconstructor(args, reconstructor, val_loader, device)
        train_loss = sum(losses) / max(1, len(losses))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_rmse": val_rmse})
        print(f"[Pretrain] epoch={epoch:03d} train_loss={train_loss:.6f} val_rmse={val_rmse:.6f}", flush=True)
        if val_rmse < best_val:
            best_val = val_rmse
            best_state = {k: v.detach().cpu().clone() for k, v in reconstructor.state_dict().items()}
    if best_state is not None:
        reconstructor.load_state_dict(best_state)
    return history


@torch.no_grad()
def evaluate_reconstructor(args, reconstructor, loader, device):
    reconstructor.eval()
    values = []
    for batch in loader:
        field = batch["field"].to(device)
        wind = batch["wind"].to(device)
        obs_mask, obs_value = make_random_observations(field, args.init_points + args.budget)
        pred_field, _ = reconstructor(obs_mask, obs_value, wind)
        values.extend(field_rmse(pred_field, field).detach().cpu().tolist())
    return sum(values) / max(1, len(values))


def collect_ppo_rollout(args, reconstructor, policy, batch, device):
    field = batch["field"].to(device)
    src_mask = batch["src_mask"].to(device)
    wind = batch["wind"].to(device)
    obs_mask, obs_value = make_random_observations(field, args.init_points)

    obs_masks = []
    obs_values = []
    pred_states = []
    winds = []
    step_ratios = []
    actions = []
    old_log_probs = []
    old_values = []
    rewards = []

    with torch.no_grad():
        pred_prev, src_prev_logits = reconstructor(obs_mask, obs_value, wind)
        rmse_prev = field_rmse(pred_prev, field)
        src_prev = source_distance(src_prev_logits, src_mask)

        for step in range(args.budget):
            pred_state, _ = reconstructor(obs_mask, obs_value, wind)
            step_ratio = torch.full((field.shape[0],), step / max(1, args.budget), device=device)
            logits, value = policy(obs_mask, obs_value, pred_state, step_ratio, wind)
            logits = logits.masked_fill(obs_mask.flatten(1) > 0.5, -1e9)
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()

            obs_masks.append(obs_mask.detach())
            obs_values.append(obs_value.detach())
            pred_states.append(pred_state.detach())
            winds.append(wind.detach())
            step_ratios.append(step_ratio.detach())
            actions.append(action.detach())
            old_log_probs.append(dist.log_prob(action).detach())
            old_values.append(value.detach())

            obs_mask, obs_value = add_actions_to_observation(field, obs_mask, obs_value, action)
            pred_new, src_new_logits = reconstructor(obs_mask, obs_value, wind)
            rmse_new = field_rmse(pred_new, field)
            src_new = source_distance(src_new_logits, src_mask)
            reward = (rmse_prev - rmse_new) + args.source_reward_weight * (src_prev - src_new) / max(field.shape[-1], field.shape[-2])
            reward = reward - args.sample_cost
            rewards.append(reward.detach())
            rmse_prev = rmse_new
            src_prev = src_new

    reward_tensor = torch.stack(rewards, dim=0)
    value_tensor = torch.stack(old_values, dim=0)
    advantages = torch.zeros_like(reward_tensor)
    last_advantage = torch.zeros_like(reward_tensor[0])
    next_value = torch.zeros_like(reward_tensor[0])
    for step in range(args.budget - 1, -1, -1):
        delta = reward_tensor[step] + args.gamma * next_value - value_tensor[step]
        last_advantage = delta + args.gamma * args.gae_lambda * last_advantage
        advantages[step] = last_advantage
        next_value = value_tensor[step]
    returns = advantages + value_tensor
    advantage_flat = advantages.flatten()
    advantage_flat = (advantage_flat - advantage_flat.mean()) / advantage_flat.std().clamp_min(1e-6)

    return {
        "obs_mask": torch.cat(obs_masks, dim=0),
        "obs_value": torch.cat(obs_values, dim=0),
        "pred_state": torch.cat(pred_states, dim=0),
        "wind": torch.cat(winds, dim=0),
        "step_ratio": torch.cat(step_ratios, dim=0),
        "action": torch.stack(actions, dim=0).flatten(),
        "old_log_prob": torch.stack(old_log_probs, dim=0).flatten(),
        "advantage": advantage_flat,
        "return": returns.flatten(),
        "mean_reward": reward_tensor.mean().item(),
    }


def update_policy_ppo(args, policy, optimizer, rollout):
    count = rollout["action"].shape[0]
    minibatch_size = count if args.ppo_minibatch_size <= 0 else min(args.ppo_minibatch_size, count)
    losses = []
    for _ in range(args.ppo_epochs):
        order = torch.randperm(count, device=rollout["action"].device)
        for start in range(0, count, minibatch_size):
            index = order[start:start + minibatch_size]
            logits, value = policy(
                rollout["obs_mask"][index],
                rollout["obs_value"][index],
                rollout["pred_state"][index],
                rollout["step_ratio"][index],
                rollout["wind"][index],
            )
            logits = logits.masked_fill(rollout["obs_mask"][index].flatten(1) > 0.5, -1e9)
            dist = torch.distributions.Categorical(logits=logits)
            log_prob = dist.log_prob(rollout["action"][index])
            ratio = torch.exp(log_prob - rollout["old_log_prob"][index])
            advantage = rollout["advantage"][index]
            unclipped = ratio * advantage
            clipped = torch.clamp(ratio, 1.0 - args.ppo_clip, 1.0 + args.ppo_clip) * advantage
            actor_loss = -torch.minimum(unclipped, clipped).mean()
            value_loss = F.mse_loss(value, rollout["return"][index])
            entropy = dist.entropy().mean()
            loss = actor_loss + args.value_loss_weight * value_loss - args.entropy_weight * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), args.grad_clip)
            optimizer.step()
            losses.append(loss.item())
    return sum(losses) / max(1, len(losses))


def train_policy(args, reconstructor, policy, train_loader, val_loader, device):
    for p in reconstructor.parameters():
        p.requires_grad_(False)
    reconstructor.eval()
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.policy_lr, weight_decay=args.weight_decay)
    best_val = float("inf")
    best_state = None
    history = []
    for epoch in range(1, args.policy_epochs + 1):
        policy.train()
        losses = []
        rewards_all = []
        iterator = tqdm(
            train_loader,
            desc=f"PPO training {epoch}/{args.policy_epochs}",
            dynamic_ncols=True,
            leave=False,
            disable=args.disable_progress,
        )
        for batch in iterator:
            rollout = collect_ppo_rollout(args, reconstructor, policy, batch, device)
            loss = update_policy_ppo(args, policy, optimizer, rollout)
            losses.append(loss)
            rewards_all.append(rollout["mean_reward"])
            iterator.set_postfix(
                loss=f"{sum(losses) / len(losses):.5f}",
                reward=f"{sum(rewards_all) / len(rewards_all):.5f}",
            )
        val_metrics = evaluate_selector(args, reconstructor, policy, val_loader, device, method="policy")
        train_loss = sum(losses) / max(1, len(losses))
        reward_avg = sum(rewards_all) / max(1, len(rewards_all))
        history.append({"epoch": epoch, "train_loss": train_loss, "train_reward": reward_avg, **val_metrics})
        print(
            f"[PPO] epoch={epoch:03d} train_loss={train_loss:.6f} reward={reward_avg:.6f} "
            f"val_final_rmse={val_metrics['final_rmse']:.6f} val_src_dist={val_metrics['final_source_distance']:.4f}",
            flush=True,
        )
        if val_metrics["final_rmse"] < best_val:
            best_val = val_metrics["final_rmse"]
            best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
    if best_state is not None:
        policy.load_state_dict(best_state)
    return history


@torch.no_grad()
def choose_uniform_actions(field, obs_mask, step, budget):
    b, _, h, w = field.shape
    grid = int(math.ceil(math.sqrt(budget + 1)))
    yy = torch.linspace(0, h - 1, grid, device=field.device).round().long()
    xx = torch.linspace(0, w - 1, grid, device=field.device).round().long()
    coords = [(int(y), int(x)) for y in yy for x in xx]
    y, x = coords[min(step, len(coords) - 1)]
    action = torch.full((b,), y * w + x, device=field.device, dtype=torch.long)
    taken = obs_mask.flatten(1)[torch.arange(b, device=field.device), action] > 0.5
    if taken.any():
        for i in torch.nonzero(taken, as_tuple=False).flatten().tolist():
            available = torch.nonzero(obs_mask[i].flatten() <= 0.5, as_tuple=False).flatten()
            action[i] = available[0]
    return action


@torch.no_grad()
def evaluate_selector(
    args,
    reconstructor,
    policy,
    loader,
    device,
    method: str,
    show_progress: bool = False,
    record_trajectory: bool = False,
):
    reconstructor.eval()
    if policy is not None:
        policy.eval()
    final_rmse = []
    final_source_distance = []
    initial_rmse = []
    trajectory_rows = []
    iterator = tqdm(
        loader,
        desc=f"Evaluate {method}",
        dynamic_ncols=True,
        leave=False,
        disable=args.disable_progress or not show_progress,
    )
    for batch_index, batch in enumerate(iterator):
        field = batch["field"].to(device)
        src_mask = batch["src_mask"].to(device)
        wind = batch["wind"].to(device)
        initial_generator = torch.Generator(device=field.device)
        initial_generator.manual_seed(args.eval_seed + batch_index)
        action_generator = torch.Generator(device=field.device)
        action_generator.manual_seed(args.eval_seed + 100000 + batch_index)
        obs_mask, obs_value = make_random_observations(
            field,
            args.init_points,
            generator=initial_generator,
        )
        pred_initial, pred_src_initial = reconstructor(obs_mask, obs_value, wind)
        initial_rmse_batch = field_rmse(pred_initial, field)
        initial_source_batch = source_distance(pred_src_initial, src_mask)
        initial_rmse.extend(initial_rmse_batch.detach().cpu().tolist())
        if record_trajectory:
            for i, sample_key in enumerate(batch["sample_key"]):
                initial_coords = torch.nonzero(obs_mask[i, 0] > 0.5, as_tuple=False)
                coord_text = "|".join(
                    f"{int(coord[1].item())},{int(coord[0].item())}"
                    for coord in initial_coords
                )
                trajectory_rows.append({
                    "method": method,
                    "sample_key": sample_key,
                    "step": 0,
                    "selected_x": "",
                    "selected_y": "",
                    "initial_points": coord_text,
                    "rmse": float(initial_rmse_batch[i].item()),
                    "source_distance": float(initial_source_batch[i].item()),
                })
        pred_after = pred_initial
        pred_src_after = pred_src_initial
        for step in range(args.budget):
            pred_state, _ = reconstructor(obs_mask, obs_value, wind)
            if method == "policy":
                step_ratio = torch.full((field.shape[0],), step / max(1, args.budget), device=device)
                logits, _ = policy(obs_mask, obs_value, pred_state, step_ratio, wind)
                logits = logits.masked_fill(obs_mask.flatten(1) > 0.5, -1e9)
                action = torch.argmax(logits, dim=1)
            elif method == "random":
                actions = []
                for i in range(field.shape[0]):
                    available = torch.nonzero(obs_mask[i].flatten() <= 0.5, as_tuple=False).flatten()
                    random_index = torch.randint(
                        0,
                        len(available),
                        (1,),
                        device=device,
                        generator=action_generator,
                    )
                    actions.append(available[random_index])
                action = torch.stack(actions).flatten()
            elif method == "uniform":
                action = choose_uniform_actions(field, obs_mask, step, args.budget)
            elif method == "oracle_high":
                scores = field.flatten(1).masked_fill(obs_mask.flatten(1) > 0.5, -1e9)
                action = torch.argmax(scores, dim=1)
            else:
                raise ValueError(f"Unknown method: {method}")
            obs_mask, obs_value = add_actions_to_observation(field, obs_mask, obs_value, action)
            pred_after, pred_src_after = reconstructor(obs_mask, obs_value, wind)
            if record_trajectory:
                step_rmse = field_rmse(pred_after, field)
                step_source = source_distance(pred_src_after, src_mask)
                width = field.shape[-1]
                for i, sample_key in enumerate(batch["sample_key"]):
                    selected_y = int((action[i] // width).item())
                    selected_x = int((action[i] % width).item())
                    trajectory_rows.append({
                        "method": method,
                        "sample_key": sample_key,
                        "step": step + 1,
                        "selected_x": selected_x,
                        "selected_y": selected_y,
                        "initial_points": "",
                        "rmse": float(step_rmse[i].item()),
                        "source_distance": float(step_source[i].item()),
                    })
        final_rmse.extend(field_rmse(pred_after, field).detach().cpu().tolist())
        final_source_distance.extend(source_distance(pred_src_after, src_mask).detach().cpu().tolist())
    metrics = {
        "initial_rmse": sum(initial_rmse) / max(1, len(initial_rmse)),
        "final_rmse": sum(final_rmse) / max(1, len(final_rmse)),
        "rmse_drop": (sum(initial_rmse) / max(1, len(initial_rmse))) - (sum(final_rmse) / max(1, len(final_rmse))),
        "final_source_distance": sum(final_source_distance) / max(1, len(final_source_distance)),
    }
    if record_trajectory:
        return metrics, trajectory_rows
    return metrics


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def serializable_args(args) -> dict:
    out = {}
    for key, value in vars(args).items():
        if isinstance(value, Path):
            out[key] = str(value)
        else:
            out[key] = value
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", "--data", dest="data", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, default=Path("runs/active_sampling"))
    parser.add_argument("--init-points", type=int, default=3)
    parser.add_argument("--budget", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--pretrain-epochs", type=int, default=20)
    parser.add_argument("--policy-epochs", type=int, default=40)
    parser.add_argument("--recon-hidden", type=int, default=64)
    parser.add_argument("--policy-hidden", type=int, default=64)
    parser.add_argument("--recon-lr", type=float, default=1e-3)
    parser.add_argument("--policy-lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--source-loss-weight", type=float, default=0.1)
    parser.add_argument("--source-reward-weight", type=float, default=0.2)
    parser.add_argument("--sample-cost", type=float, default=0.0)
    parser.add_argument("--entropy-weight", type=float, default=0.01)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--ppo-clip", type=float, default=0.2)
    parser.add_argument("--ppo-minibatch-size", type=int, default=0)
    parser.add_argument("--value-loss-weight", type=float, default=0.5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    parser.add_argument("--max-test-samples", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-seed", type=int, default=2026)
    parser.add_argument("--disable-progress", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.init_points <= 0:
        raise ValueError("--init-points must exceed 0")
    if args.budget <= 0:
        raise ValueError("--budget must exceed 0")
    if not 0.0 <= args.gamma <= 1.0:
        raise ValueError("--gamma must lie in [0, 1]")
    if not 0.0 <= args.gae_lambda <= 1.0:
        raise ValueError("--gae-lambda must lie in [0, 1]")
    if args.ppo_epochs <= 0:
        raise ValueError("--ppo-epochs must exceed 0")
    if args.ppo_clip <= 0:
        raise ValueError("--ppo-clip must exceed 0")

    seed_all(args.seed)
    device = torch.device(args.device)
    args.outdir.mkdir(parents=True, exist_ok=True)
    if any(args.outdir.iterdir()):
        raise FileExistsError(f"Select an empty output directory: {args.outdir}")

    train_ds = TimeMeanGasDataset(args.data, "train", args.max_train_samples)
    val_ds = TimeMeanGasDataset(args.data, "val", args.max_val_samples)
    test_ds = TimeMeanGasDataset(args.data, "test", args.max_test_samples)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    reconstructor = TimeMeanReconstructor(hidden=args.recon_hidden).to(device)
    policy = ActiveSamplingPolicy(hidden=args.policy_hidden).to(device)

    pretrain_history = pretrain_reconstructor(args, reconstructor, train_loader, val_loader, device)
    policy_history = train_policy(args, reconstructor, policy, train_loader, val_loader, device)

    methods = ["policy", "random", "uniform", "oracle_high"]
    summary_rows = []
    trajectory_rows = []
    for method in methods:
        metrics, method_trajectory = evaluate_selector(
            args,
            reconstructor,
            policy if method == "policy" else None,
            test_loader,
            device,
            method,
            show_progress=True,
            record_trajectory=True,
        )
        summary = {"method": method, **metrics}
        summary_rows.append(summary)
        trajectory_rows.extend(method_trajectory)
        print("[Test]", json.dumps(summary, ensure_ascii=False), flush=True)

    torch.save(
        {
            "data_partition": train_ds.data_partition,
            "reconstructor_state": reconstructor.state_dict(),
            "policy_state": policy.state_dict(),
            "args": serializable_args(args),
        },
        args.outdir / "active_sampling_time_mean.pth",
    )
    write_csv(args.outdir / "pretrain_history.csv", pretrain_history)
    write_csv(args.outdir / "policy_history.csv", policy_history)
    write_csv(args.outdir / "test_summary.csv", summary_rows)
    write_csv(args.outdir / "selection_trajectories.csv", trajectory_rows)
    (args.outdir / "config.json").write_text(
        json.dumps(serializable_args(args), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Writing results to: {args.outdir}", flush=True)


if __name__ == "__main__":
    main()
