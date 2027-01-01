# =========================================================================
# 独立脚本：experiments/simulation/train_diffusion_prior.py
# 用来单独独立训练扩散模型
# =========================================================================
import os
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm.auto import tqdm
from diffusers import DDPMScheduler
from models.diffusion_prior import build_diffusion_model
import torch.cuda.amp as amp
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from train import build_loaders, seed_all

def train_diffusion():
    seed_all(42)
    torch.backends.cudnn.benchmark = True
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    grid_size = 128
    data_root = "data/gas_dataset_samples_128_temporal.h5"
    training_samples = 1600
    batch_size = 32
    seq_len = 8
    stride = 4
    num_workers = 8
    epochs = 200
    lr = 1e-4

    print("========== 正在初始化 Diffusion 预训练 ==========")

    train_loader, val_loader, _ = build_loaders(
        batch_size=batch_size, training_samples=training_samples,
        grid_size=grid_size, data_root=data_root, num_workers=num_workers,
        stride=stride, seq_len=seq_len
    )

    model = build_diffusion_model(grid_size, seq_len, device)

    # === 1. 初始化 EMA 模型 ===
    ema_model = AveragedModel(
        model, multi_avg_fn=get_ema_multi_avg_fn(0.9999)
    ).to(device)

    noise_scheduler = DDPMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2")

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = amp.GradScaler(enabled=use_cuda)

    os.makedirs("diffusion_checkpoints", exist_ok=True)
    best_val_loss = float('inf')
    val_generator = torch.Generator(device=device)
    global_step = 0
    ema_warmup_steps = 500

    for epoch in range(1, epochs + 1):
        model.train()
        total_train_loss = 0
        train_samples_count = 0 # 按样本数平均

        progress_bar = tqdm(train_loader, desc=f"Train Epoch {epoch}/{epochs}")

        for step, batch in enumerate(progress_bar):
            conc_seq = batch[0]
            clean_images = conc_seq[:, :, 0, :, :].float().to(device)
            bsz = clean_images.shape[0]

            clean_images_clipped = torch.clamp(clean_images, min=0.0, max=1.0)
            clean_images_norm = clean_images_clipped * 2.0 - 1.0

            noise = torch.randn_like(clean_images_norm)
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=device).long()
            noisy_images = noise_scheduler.add_noise(clean_images_norm, noise, timesteps)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast("cuda", enabled=use_cuda):
                noise_pred = model(noisy_images, timesteps, return_dict=False)[0]
                loss = F.mse_loss(noise_pred, noise)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            #  EMA 更新
            global_step += 1
            if global_step <= ema_warmup_steps:
                # 预热期：直接同步最新权重，保证 val 评估的是最新的可用模型
               with torch.no_grad():
                    for ema_param, model_param in zip(ema_model.module.parameters(), model.parameters()):
                        ema_param.data.copy_(model_param.data)
            else:
                # 度过预热期：开始指数平滑
                ema_model.update_parameters(model)

            total_train_loss += loss.item() * bsz
            train_samples_count += bsz

            if step % 5 == 0:
                current_lr = optimizer.param_groups[0]['lr']
                progress_bar.set_postfix({"mse": f"{loss.item():.5f}", "lr": f"{current_lr:.2e}"})

        lr_scheduler.step()
        avg_train_loss = total_train_loss / train_samples_count

        # ==========================================
        # 验证阶段
        # ==========================================
        ema_model.eval()
        total_val_loss = 0
        val_samples_count = 0

        val_generator.manual_seed(999)
        eval_timesteps = [100, 500, 900]

        with torch.no_grad():
            for batch in val_loader:
                conc_seq = batch[0]
                clean_images = conc_seq[:, :, 0, :, :].float().to(device)

                clean_images_clipped = torch.clamp(clean_images, min=0.0, max=1.0)
                clean_images_norm = clean_images_clipped * 2.0 - 1.0
                bsz = clean_images_norm.shape[0]

                noise = torch.randn(clean_images_norm.shape, generator=val_generator, device=device)
                batch_val_loss = 0

                for t_val in eval_timesteps:
                    timesteps = torch.full((bsz,), t_val, device=device, dtype=torch.long)
                    noisy_images = noise_scheduler.add_noise(clean_images_norm, noise, timesteps)

                    with torch.autocast("cuda", enabled=use_cuda):
                        noise_pred = ema_model(noisy_images, timesteps, return_dict=False)[0]
                        v_loss = F.mse_loss(noise_pred, noise)
                        batch_val_loss += v_loss.item()

                total_val_loss += (batch_val_loss / len(eval_timesteps)) * bsz
                val_samples_count += bsz

        avg_val_loss = total_val_loss / val_samples_count
        print(f"[Epoch {epoch}] Train MSE: {avg_train_loss:.5f} | EMA Val MSE: {avg_val_loss:.5f}")
        prior = {
            "state_dict": ema_model.module.state_dict(), "data_root": data_root,
            "data_partition": train_loader.dataset.data_partition,
            "grid_size": grid_size, "seq_len": seq_len, "epoch": epoch,
        }

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(prior, "diffusion_checkpoints/best_diffusion_prior.pth")
            print("Saved checkpoint with lowest validation EMA loss.")

        torch.save(prior, "diffusion_checkpoints/latest_diffusion_prior.pth")

if __name__ == "__main__":
    train_diffusion()
