"""Generate a sample grid from a trained checkpoint.

Example:
    python sample.py --checkpoint outputs/checkpoints/model_final.pt --ddim-steps 50
"""

import argparse

import torch
from torchvision.utils import make_grid, save_image

from src.diffusion import GaussianDiffusion
from src.model import UNet


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--num-samples", type=int, default=16)
    p.add_argument("--ddim-steps", type=int, default=50)
    p.add_argument("--use-ema", action="store_true", default=True)
    p.add_argument("--full-ddpm", action="store_true", help="Use the full 1000-step sampler instead of DDIM")
    p.add_argument("--out", type=str, default="sample_grid.png")
    return p.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(args.checkpoint, map_location=device)
    model = UNet(base_channels=ckpt["args"]["base_channels"]).to(device)
    model.load_state_dict(ckpt["ema"] if args.use_ema else ckpt["model"])
    model.eval()

    diffusion = GaussianDiffusion(timesteps=ckpt["args"]["timesteps"], device=device)
    shape = (args.num_samples, 3, 32, 32)

    if args.full_ddpm:
        samples = diffusion.ddpm_sample(model, shape, device)
    else:
        samples = diffusion.ddim_sample(model, shape, device, ddim_steps=args.ddim_steps)

    samples = (samples.clamp(-1, 1) + 1) / 2
    grid = make_grid(samples, nrow=4)
    save_image(grid, args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
