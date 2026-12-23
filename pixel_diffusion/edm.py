"""EDM denoiser and loss (Karras et al., 2022), autoguidance (Karras et al., 2024) and Restart sampling (Xu et al., 2023)."""
import math

import torch
import torch.nn as nn

from .unet import UNet

SIGMA_DATA = 0.5


class Denoiser(nn.Module):
    """`denoiser(x, sigma)` predicts the clean image.

    The network works on 10 channels: a 1x1 convolution maps RGB to 10 channels before the UNet and
    another maps back afterwards. Resolution stays at 32x32, so nothing is compressed.
    """

    def __init__(self, adapter_channels=10, **unet_config):
        super().__init__()
        self.config = dict(adapter_channels=adapter_channels, **unet_config)
        self.adapter_in = nn.Conv2d(3, adapter_channels, 1)
        self.net = UNet(in_channels=adapter_channels, **unet_config)
        self.adapter_out = nn.Conv2d(adapter_channels, 3, 1)

    def forward(self, x, sigma):
        sigma = torch.as_tensor(sigma, dtype=x.dtype, device=x.device).expand(x.shape[0])
        s = sigma.view(-1, 1, 1, 1)
        total = (s ** 2 + SIGMA_DATA ** 2).sqrt()
        c_skip, c_out, c_in = SIGMA_DATA ** 2 / total ** 2, s * SIGMA_DATA / total, 1 / total
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            f = self.adapter_out(self.net(self.adapter_in(c_in * x), sigma.log() / 4))
        return c_skip * x + c_out * f.float()


def edm_loss(denoiser, images, p_mean=-1.2, p_std=1.2):
    """Weighted denoising loss with log-normal noise levels."""
    sigma = (torch.randn(len(images), device=images.device) * p_std + p_mean).exp()
    s = sigma.view(-1, 1, 1, 1)
    weight = (s ** 2 + SIGMA_DATA ** 2) / (s * SIGMA_DATA) ** 2
    denoised = denoiser(images + torch.randn_like(images) * s, sigma)
    return (weight * (denoised - images) ** 2).mean()


def autoguided(model, guide=None, weight=0.0):
    """Return D(x) + w * (D(x) - D_guide(x)), where the guide is a smaller, less trained model. No labels are used."""
    def denoise(x, sigma):
        d = model(x, sigma)
        if guide is not None and weight:
            d = d + weight * (d - guide(x, sigma))
        return d
    return denoise


def karras_sigmas(steps, sigma_max=80.0, sigma_min=0.002, rho=7.0, device="cpu"):
    i = torch.arange(steps, dtype=torch.float64, device=device) / max(steps - 1, 1)
    return (sigma_max ** (1 / rho) + i * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho


def heun(denoise, x, sigmas):
    """Second-order Heun steps through decreasing noise levels. A final level of 0 uses an Euler step."""
    def d_fn(x, sigma):
        return denoise(x.float(), sigma.float()).double()

    for cur, nxt in zip(sigmas[:-1], sigmas[1:]):
        slope = (x - d_fn(x, cur)) / cur
        x_next = x + (nxt - cur) * slope
        if nxt > 0:
            slope_next = (x_next - d_fn(x_next, nxt)) / nxt
            x_next = x + (nxt - cur) * 0.5 * (slope + slope_next)
        x = x_next
    return x


@torch.no_grad()
def sample(denoise, noise, steps=18, restarts=2, restart_steps=3, restart_min=0.06, restart_max=0.30):
    """Heun sampler with Restart.

    On reaching `restart_min`, fresh noise lifts the sample back to `restart_max` and that stretch is
    solved again, `restarts` times. This corrects errors made earlier at a small extra cost.
    """
    device = noise.device
    sigmas, zero = karras_sigmas(steps, device=device), torch.zeros(1, dtype=torch.float64, device=device)
    x = noise.double() * sigmas[0]
    if restarts == 0:
        return heun(denoise, x, torch.cat([sigmas, zero])).float()
    pivot = torch.tensor([restart_min], dtype=torch.float64, device=device)
    sigmas = torch.cat([sigmas, pivot]).unique().flip(0)
    k = int((sigmas - restart_min).abs().argmin())
    loop = karras_sigmas(restart_steps + 1, restart_max, restart_min, device=device)
    x = heun(denoise, x, sigmas[:k + 1])
    for _ in range(restarts):
        x = x + math.sqrt(restart_max ** 2 - restart_min ** 2) * torch.randn_like(x)
        x = heun(denoise, x, loop)
    return heun(denoise, x, torch.cat([sigmas[k:], zero])).float()
