"""Gaussian diffusion: forward noising process, training loss, and both the
ancestral DDPM sampler (Ho et al., 2020) and the deterministic DDIM sampler
(Song et al., 2020) for fast few-step inference.
"""

import torch
import torch.nn.functional as F


def linear_beta_schedule(timesteps: int, beta_start: float = 1e-4, beta_end: float = 0.02):
    return torch.linspace(beta_start, beta_end, timesteps)


class GaussianDiffusion:
    def __init__(self, timesteps: int = 1000, device: str = "cpu"):
        self.timesteps = timesteps
        self.device = device

        betas = linear_beta_schedule(timesteps).to(device)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self.betas = betas
        self.alphas_cumprod = alphas_cumprod
        self.alphas_cumprod_prev = alphas_cumprod_prev
        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
        self.posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)

    def _extract(self, a: torch.Tensor, t: torch.Tensor, shape) -> torch.Tensor:
        out = a.gather(0, t)
        return out.reshape(t.shape[0], *((1,) * (len(shape) - 1)))

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Sample x_t from the forward process q(x_t | x_0) in closed form."""
        mean = self._extract(self.sqrt_alphas_cumprod, t, x0.shape) * x0
        var = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x0.shape) * noise
        return mean + var

    def training_loss(self, model, x0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Simplified objective from Ho et al.: predict the noise added to x0."""
        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)
        predicted_noise = model(x_t, t)
        return F.mse_loss(predicted_noise, noise)

    @torch.no_grad()
    def ddpm_sample(self, model, shape, device):
        """Full T-step ancestral sampler."""
        x = torch.randn(shape, device=device)
        for i in reversed(range(self.timesteps)):
            t = torch.full((shape[0],), i, device=device, dtype=torch.long)
            predicted_noise = model(x, t)

            alpha = self._extract(1.0 - self.betas, t, x.shape)
            alpha_cumprod = self._extract(self.alphas_cumprod, t, x.shape)
            beta = self._extract(self.betas, t, x.shape)

            mean = (1 / torch.sqrt(alpha)) * (
                x - beta / torch.sqrt(1 - alpha_cumprod) * predicted_noise
            )
            if i > 0:
                noise = torch.randn_like(x)
                variance = self._extract(self.posterior_variance, t, x.shape)
                x = mean + torch.sqrt(variance) * noise
            else:
                x = mean
        return x

    @torch.no_grad()
    def ddim_sample(self, model, shape, device, ddim_steps: int = 50, eta: float = 0.0):
        """Deterministic (eta=0) DDIM sampler over a strided subsequence of
        timesteps, for much faster inference than the full T-step DDPM chain.
        """
        step_indices = torch.linspace(0, self.timesteps - 1, ddim_steps, device=device).long()
        step_indices = torch.flip(step_indices, dims=(0,))

        x = torch.randn(shape, device=device)
        for idx, i in enumerate(step_indices):
            t = torch.full((shape[0],), int(i), device=device, dtype=torch.long)
            predicted_noise = model(x, t)

            alpha_cumprod_t = self.alphas_cumprod[i]
            if idx + 1 < len(step_indices):
                alpha_cumprod_prev = self.alphas_cumprod[step_indices[idx + 1]]
            else:
                alpha_cumprod_prev = torch.tensor(1.0, device=device)

            pred_x0 = (x - torch.sqrt(1 - alpha_cumprod_t) * predicted_noise) / torch.sqrt(
                alpha_cumprod_t
            )
            sigma = eta * torch.sqrt(
                (1 - alpha_cumprod_prev)
                / (1 - alpha_cumprod_t)
                * (1 - alpha_cumprod_t / alpha_cumprod_prev)
            )
            dir_xt = torch.sqrt(1 - alpha_cumprod_prev - sigma ** 2) * predicted_noise
            noise = torch.randn_like(x) if eta > 0 else 0.0
            x = torch.sqrt(alpha_cumprod_prev) * pred_x0 + dir_xt + sigma * noise
        return x
