"""Train a small DDPM on CIFAR-10.

Example:
    python train.py --steps 20000 --batch-size 128
"""

import argparse
import csv
import itertools
import os
import time

import torch
from torchvision.utils import make_grid, save_image
from tqdm import tqdm

from src.dataset import cifar10_dataloader
from src.diffusion import GaussianDiffusion
from src.ema import EMA
from src.model import UNet


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--base-channels", type=int, default=64)
    p.add_argument("--timesteps", type=int, default=1000)
    p.add_argument("--sample-every", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--data-dir", type=str, default="./data")
    p.add_argument("--output-dir", type=str, default="./outputs")
    p.add_argument("--num-workers", type=int, default=4)
    return p.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    samples_dir = os.path.join(args.output_dir, "samples")
    ckpt_dir = os.path.join(args.output_dir, "checkpoints")
    os.makedirs(samples_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    loader = cifar10_dataloader(args.data_dir, args.batch_size, args.num_workers)
    loop_loader = itertools.chain.from_iterable(itertools.repeat(loader))

    model = UNet(base_channels=args.base_channels).to(device)
    diffusion = GaussianDiffusion(timesteps=args.timesteps, device=device)
    ema = EMA(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))

    log_path = os.path.join(args.output_dir, "loss_log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["step", "loss", "elapsed_sec"])

    start = time.time()
    running_loss = 0.0
    pbar = tqdm(range(1, args.steps + 1))
    for step in pbar:
        x, _ = next(loop_loader)
        x = x.to(device, non_blocking=True)
        t = torch.randint(0, args.timesteps, (x.shape[0],), device=device)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, enabled=(device == "cuda")):
            loss = diffusion.training_loss(model, x, t)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        ema.update(model)

        running_loss += loss.item()

        if step % args.log_every == 0:
            avg_loss = running_loss / args.log_every
            running_loss = 0.0
            pbar.set_description(f"step {step} loss {avg_loss:.4f}")
            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow([step, avg_loss, round(time.time() - start, 1)])

        if step % args.sample_every == 0 or step == args.steps:
            model.eval()
            samples = diffusion.ddim_sample(
                ema.shadow, (16, 3, 32, 32), device, ddim_steps=50
            )
            samples = (samples.clamp(-1, 1) + 1) / 2
            grid = make_grid(samples, nrow=4)
            save_image(grid, os.path.join(samples_dir, f"step_{step:06d}.png"))
            model.train()

    torch.save(
        {"model": model.state_dict(), "ema": ema.shadow.state_dict(), "args": vars(args)},
        os.path.join(ckpt_dir, "model_final.pt"),
    )
    print(f"Done. Checkpoint saved to {ckpt_dir}/model_final.pt")


if __name__ == "__main__":
    main()
