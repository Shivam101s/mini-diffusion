import torch

from src.diffusion import GaussianDiffusion, linear_beta_schedule


def test_beta_schedule_is_monotonic_and_in_range():
    betas = linear_beta_schedule(1000)
    assert betas.shape == (1000,)
    assert torch.all(betas[1:] >= betas[:-1])
    assert betas.min() > 0 and betas.max() < 1


def test_alphas_cumprod_decreases_towards_zero():
    diffusion = GaussianDiffusion(timesteps=1000)
    assert diffusion.alphas_cumprod[0] > diffusion.alphas_cumprod[-1]
    assert diffusion.alphas_cumprod[-1] < 0.1


def test_q_sample_at_t0_is_close_to_original():
    diffusion = GaussianDiffusion(timesteps=1000)
    x0 = torch.randn(4, 3, 8, 8)
    t = torch.zeros(4, dtype=torch.long)
    noise = torch.randn_like(x0)
    x_t = diffusion.q_sample(x0, t, noise)
    # At t=0, alphas_cumprod[0] is very close to 1, so x_t should be close to x0
    assert torch.allclose(x_t, x0, atol=0.1)


def test_q_sample_output_shape_matches_input():
    diffusion = GaussianDiffusion(timesteps=1000)
    x0 = torch.randn(4, 3, 8, 8)
    t = torch.randint(0, 1000, (4,))
    noise = torch.randn_like(x0)
    x_t = diffusion.q_sample(x0, t, noise)
    assert x_t.shape == x0.shape


def test_training_loss_is_scalar_and_finite():
    from src.model import UNet

    model = UNet(base_channels=16, channel_mults=(1, 2), num_res_blocks=1, attn_resolutions=(16,), image_size=32)
    diffusion = GaussianDiffusion(timesteps=1000)
    x0 = torch.randn(2, 3, 32, 32)
    t = torch.randint(0, 1000, (2,))
    loss = diffusion.training_loss(model, x0, t)
    assert loss.dim() == 0
    assert torch.isfinite(loss)


def test_ddim_sample_produces_correct_shape():
    from src.model import UNet

    model = UNet(base_channels=16, channel_mults=(1, 2), num_res_blocks=1, attn_resolutions=(16,), image_size=32)
    diffusion = GaussianDiffusion(timesteps=1000)
    samples = diffusion.ddim_sample(model, (2, 3, 32, 32), "cpu", ddim_steps=5)
    assert samples.shape == (2, 3, 32, 32)
    assert torch.isfinite(samples).all()
