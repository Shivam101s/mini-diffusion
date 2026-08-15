import copy

import torch


class EMA:
    """Exponential moving average of model weights, tracked alongside the raw
    training weights. Sampling from the EMA weights gives noticeably cleaner
    samples than the raw (still-noisy) optimizer trajectory.
    """

    def __init__(self, model: torch.nn.Module, decay: float = 0.9995):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        for shadow_p, p in zip(self.shadow.parameters(), model.parameters()):
            shadow_p.mul_(self.decay).add_(p, alpha=1 - self.decay)
        for shadow_b, b in zip(self.shadow.buffers(), model.buffers()):
            shadow_b.copy_(b)
