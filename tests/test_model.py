import torch

from src.model import UNet


def test_unet_preserves_shape():
    model = UNet(base_channels=16, channel_mults=(1, 2), num_res_blocks=1, attn_resolutions=(16,), image_size=32)
    x = torch.randn(2, 3, 32, 32)
    t = torch.randint(0, 1000, (2,))
    out = model(x, t)
    assert out.shape == x.shape


def test_unet_different_timesteps_give_different_output():
    model = UNet(base_channels=16, channel_mults=(1, 2), num_res_blocks=1, attn_resolutions=(16,), image_size=32)
    x = torch.randn(1, 3, 32, 32)
    out_t0 = model(x, torch.tensor([0]))
    out_t500 = model(x, torch.tensor([500]))
    assert not torch.allclose(out_t0, out_t500)
