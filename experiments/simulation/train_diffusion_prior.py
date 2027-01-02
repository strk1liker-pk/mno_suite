import argparse
import csv
from pathlib import Path

import torch
import torch.nn.functional as F
from models.diffusion_prior import build_diffusion_model
from torch.optim import AdamW
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from tqdm.auto import tqdm

from datasets.splits import check_partition
from train import build_loaders, compute_rigorous_ssim, seed_all


def normalize_clean(conc_seq: torch.Tensor) -> torch.Tensor:
    clean = conc_seq[:, :, 0, :, :].float()
    clean = torch.clamp(clean, 0.0, 1.0)
    return clean * 2.0 - 1.0


def parse_int_list(text: str) -> list[int]:
    values = sorted({int(item.strip()) for item in text.split(",") if item.strip()})
    if not values:
        raise ValueError("expected at least one integer")
    return values


@torch.no_grad()
def validate(model, val_loader, noise_scheduler, device, use_cuda: bool, eval_timesteps: list[int]) -> dict[str, float]:
    model.eval()
    total_noise_mse = 0.0
    total_x0_squared_error = 0.0
    total_x0_values = 0
    total_x0_ssim = 0.0
    total_count = 0
    generator = torch.Generator(device=device)
    generator.manual_seed(999)

    for batch in tqdm(val_loader, desc="Val", dynamic_ncols=True, leave=False):
        clean_norm = normalize_clean(batch[0].to(device))
        bsz = clean_norm.shape[0]
        noise = torch.randn(clean_norm.shape, generator=generator, device=device)
        batch_noise_mse = 0.0
        batch_x0_squared_error = 0.0
        batch_x0_values = 0
        batch_x0_ssim = 0.0

        for timestep_value in eval_timesteps:
            timesteps = torch.full((bsz,), timestep_value, device=device, dtype=torch.long)
            noisy = noise_scheduler.add_noise(clean_norm, noise, timesteps)
            with torch.autocast("cuda", enabled=use_cuda):
                noise_pred = model(noisy, timesteps, return_dict=False)[0]
                batch_noise_mse += F.mse_loss(noise_pred, noise).item()

            alpha_bar = noise_scheduler.alphas_cumprod[timestep_value].to(
                device=device, dtype=clean_norm.dtype
            )
            x0_pred = (
                noisy - torch.sqrt(1.0 - alpha_bar) * noise_pred
            ) / torch.sqrt(alpha_bar.clamp_min(1.0e-12))
            x0_pred = x0_pred.clamp(-1.0, 1.0)
            x0_true = (clean_norm + 1.0) * 0.5
            x0_pred_unit = (x0_pred + 1.0) * 0.5
            batch_x0_squared_error += F.mse_loss(
                x0_pred_unit, x0_true, reduction="sum"
            ).item()
            batch_x0_values += x0_true.numel()
            batch_x0_ssim += compute_rigorous_ssim(
                x0_pred_unit.unsqueeze(2), x0_true.unsqueeze(2)
            )

        total_noise_mse += (batch_noise_mse / len(eval_timesteps)) * bsz
        total_x0_squared_error += batch_x0_squared_error
        total_x0_values += batch_x0_values
        total_x0_ssim += (batch_x0_ssim / len(eval_timesteps)) * bsz
        total_count += bsz

    return {
        "noise_mse": total_noise_mse / max(1, total_count),
        "x0_rmse": (total_x0_squared_error / max(1, total_x0_values)) ** 0.5,
        "x0_ssim": total_x0_ssim / max(1, total_count),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=str,
        required=True,
    )
    parser.add_argument("--outdir", default="runs/prior/checkpoints")
    parser.add_argument("--best-filename", type=str, default="best_diffusion_prior.pth")
    parser.add_argument("--latest-filename", type=str, default="latest_diffusion_prior.pth")
    parser.add_argument("--grid-size", type=int, default=128)
    parser.add_argument("--training-samples", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq_len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--ema-warmup-steps", type=int, default=500)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument(
        "--save-epochs",
        default=None,
        help="Comma-separated EMA checkpoint epochs used by prior-quality sensitivity tests.",
    )
    parser.add_argument(
        "--eval-timesteps",
        default="10,50,100,200,300",
        help="Fixed diffusion timesteps used for comparable prior-quality validation.",
    )
    parser.add_argument("--quality-csv", default="prior_quality_history.csv")
    parser.add_argument("--resume", default=None, help="Resume diffusion-prior training from latest checkpoint.")
    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("--epochs must be positive")
    save_epochs = parse_int_list(args.save_epochs) if args.save_epochs else []
    eval_timesteps = parse_int_list(args.eval_timesteps)
    invalid_epochs = [epoch for epoch in save_epochs if epoch < 1 or epoch > args.epochs]
    if invalid_epochs:
        raise ValueError(f"save epochs outside [1, {args.epochs}]: {invalid_epochs}")
    if any(step < 0 or step >= 1000 for step in eval_timesteps):
        raise ValueError("eval timesteps must lie in [0, 999]")

    seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    use_cuda = torch.cuda.is_available() and not args.no_amp
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("[Prior] Denoiser pretraining")
    print(f"[Data] {args.data_root}")
    print(f"[Device] {device} | amp={use_cuda}")

    train_loader, val_loader, _ = build_loaders(
        batch_size=args.batch_size,
        training_samples=args.training_samples,
        grid_size=args.grid_size,
        data_root=args.data_root,
        num_workers=args.num_workers,
        stride=args.stride,
        seq_len=args.seq_len,
    )

    from diffusers import DDPMScheduler

    model = build_diffusion_model(args.grid_size, args.seq_len, device)
    ema_model = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(args.ema_decay)).to(device)
    noise_scheduler = DDPMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2")

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=1e-6,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=use_cuda)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    best_path = outdir / args.best_filename
    latest_path = outdir / args.latest_filename
    quality_path = outdir / args.quality_csv
    targets = [best_path, latest_path, quality_path, *(
        outdir / f"diffusion_prior_epoch_{epoch:03d}.pth" for epoch in save_epochs)]
    if len(set(targets)) != len(targets) or any(p.parent != outdir for p in targets):
        parser.error("Specify distinct filenames inside --outdir")
    if args.resume and Path(args.resume).resolve() != latest_path.resolve():
        parser.error(f"Use --resume {latest_path} in the original prior directory")
    if not args.resume and any(path.exists() for path in targets):
        raise FileExistsError(f"Existing prior outputs in {outdir}; choose a fresh directory or --resume")

    best_val_loss = float("inf")
    global_step = 0
    start_epoch = 1
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.is_file():
            raise FileNotFoundError(f"resume checkpoint not found: {resume_path}")
        resume_blob = torch.load(resume_path, map_location=device)
        check_partition(resume_blob, train_loader.dataset.data_partition)
        model.load_state_dict(resume_blob.get("model_state_dict", resume_blob["state_dict"]))
        ema_model.module.load_state_dict(resume_blob["state_dict"])
        ema_model.n_averaged.fill_(int(resume_blob.get("ema_n_averaged", 0)))
        if "optimizer_state_dict" in resume_blob:
            optimizer.load_state_dict(resume_blob["optimizer_state_dict"])
        if "lr_scheduler_state_dict" in resume_blob:
            lr_scheduler.load_state_dict(resume_blob["lr_scheduler_state_dict"])
        if "scaler_state_dict" in resume_blob:
            scaler.load_state_dict(resume_blob["scaler_state_dict"])
        best_val_loss = float(resume_blob.get("best_val_loss", best_val_loss))
        global_step = int(resume_blob.get("global_step", 0))
        start_epoch = int(resume_blob.get("epoch", 0)) + 1
        if start_epoch > args.epochs:
            raise ValueError("The requested prior training is already complete")
        print(f"[Resume] {resume_path} -> start_epoch={start_epoch}")
    print(f"[Sensitivity] save_epochs={save_epochs} eval_timesteps={eval_timesteps}")
    quality_mode = "a" if start_epoch > 1 and quality_path.is_file() else "w"
    with quality_path.open(quality_mode, encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["epoch", "train_noise_mse", "val_noise_mse", "val_x0_rmse", "val_x0_ssim"],
        )
        if quality_mode == "w":
            writer.writeheader()

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        total_train_loss = 0.0
        total_count = 0

        progress = tqdm(train_loader, desc=f"Train {epoch}/{args.epochs}", dynamic_ncols=True)
        for batch in progress:
            clean_norm = normalize_clean(batch[0].to(device))
            bsz = clean_norm.shape[0]
            noise = torch.randn_like(clean_norm)
            timesteps = torch.randint(
                0,
                noise_scheduler.config.num_train_timesteps,
                (bsz,),
                device=device,
            ).long()
            noisy = noise_scheduler.add_noise(clean_norm, noise, timesteps)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=use_cuda):
                noise_pred = model(noisy, timesteps, return_dict=False)[0]
                loss = F.mse_loss(noise_pred, noise)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            global_step += 1
            if global_step <= args.ema_warmup_steps:
                with torch.no_grad():
                    for ema_param, model_param in zip(ema_model.module.parameters(), model.parameters()):
                        ema_param.copy_(model_param)
            else:
                ema_model.update_parameters(model)

            total_train_loss += loss.item() * bsz
            total_count += bsz
            progress.set_postfix(
                {
                    "mse": f"{loss.item():.5f}",
                    "lr": f"{optimizer.param_groups[0]['lr']:.2e}",
                }
            )

        lr_scheduler.step()
        avg_train_loss = total_train_loss / max(1, total_count)
        val_metrics = validate(ema_model, val_loader, noise_scheduler, device, use_cuda, eval_timesteps)
        avg_val_loss = val_metrics["noise_mse"]

        print(
            f"[Epoch {epoch:03d}/{args.epochs}] "
            f"Train MSE={avg_train_loss:.6f} | EMA Val MSE={avg_val_loss:.6f} "
            f"| x0 RMSE={val_metrics['x0_rmse']:.6f} | x0 SSIM={val_metrics['x0_ssim']:.6f} "
            f"| best={best_val_loss:.6f}"
        )

        with quality_path.open("a", encoding="utf-8", newline="") as stream:
            csv.writer(stream).writerow(
                [epoch, avg_train_loss, avg_val_loss, val_metrics["x0_rmse"], val_metrics["x0_ssim"]]
            )

        prior_blob = {
            "state_dict": ema_model.module.state_dict(),
            "data_partition": train_loader.dataset.data_partition,
            "data_root": args.data_root,
            "grid_size": args.grid_size,
            "seq_len": args.seq_len,
            "epoch": epoch,
            "best_val_loss": min(best_val_loss, avg_val_loss),
            "val_noise_mse": avg_val_loss,
            "val_x0_rmse": val_metrics["x0_rmse"],
            "val_x0_ssim": val_metrics["x0_ssim"],
        }
        latest_blob = {
            **prior_blob,
            "model_state_dict": model.state_dict(),
            "ema_n_averaged": int(ema_model.n_averaged.item()),
            "optimizer_state_dict": optimizer.state_dict(),
            "lr_scheduler_state_dict": lr_scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "global_step": global_step,
        }
        torch.save(latest_blob, latest_path)
        if epoch in save_epochs:
            epoch_path = outdir / f"diffusion_prior_epoch_{epoch:03d}.pth"
            torch.save(prior_blob, epoch_path)
            print(f"[Sensitivity Checkpoint] saved: {epoch_path}")
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_blob = {**prior_blob, "best_val_loss": avg_val_loss}
            torch.save(best_blob, best_path)
            print(f"[New Best] saved: {best_path}")

    if not best_path.is_file():
        raise RuntimeError("Prior training did not produce a validation-selected checkpoint")
    print(f"[Done] best checkpoint: {best_path}")
    print(f"[Done] quality history: {quality_path}")


if __name__ == "__main__":
    main()
