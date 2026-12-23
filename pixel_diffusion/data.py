"""CIFAR-10 images, checkpoints and training helpers."""
import copy
import math
import os

import numpy as np
import torch

from .edm import Denoiser


def load_cifar10_train(root="data"):
    """All 50,000 training images as float tensors in [-1, 1]. Labels are not read."""
    from torchvision.datasets import CIFAR10
    images = CIFAR10(root, train=True, download=True).data
    return torch.from_numpy(images).permute(0, 3, 1, 2).float() / 127.5 - 1


def random_flip(x):
    flip = torch.rand(len(x), device=x.device)[:, None, None, None] < 0.5
    return torch.where(flip, x.flip(3), x)


def save_pngs(images, folder, start=0):
    from PIL import Image
    os.makedirs(folder, exist_ok=True)
    pixels = ((images.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).cpu().permute(0, 2, 3, 1).numpy()
    for i, image in enumerate(pixels):
        Image.fromarray(np.ascontiguousarray(image)).save(os.path.join(folder, f"{start + i:06d}.png"))


class EMA:
    """Average of the weights with a half-life measured in training images."""

    def __init__(self, model, batch_size, half_life=500_000):
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay = 0.5 ** (batch_size / half_life)

    @torch.no_grad()
    def update(self, model):
        for averaged, current in zip(self.model.parameters(), model.parameters()):
            averaged.lerp_(current, 1 - self.decay)


def cosine_lr(step, total, base, warmup, decay_start, floor=1e-5):
    """Linear warm-up, constant, then cosine decay from `decay_start` to `floor`."""
    if step < warmup:
        return base * step / warmup
    if step < decay_start:
        return base
    progress = (step - decay_start) / max(total - decay_start, 1)
    return floor + 0.5 * (base - floor) * (1 + math.cos(math.pi * min(progress, 1)))


def save_model(path, model):
    torch.save({"state": model.state_dict(), "config": model.config}, path)


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = Denoiser(**ck["config"])
    model.load_state_dict(ck["state"])
    return model.to(device).eval().requires_grad_(False)
