"""Generate images with autoguidance and Restart, and optionally compute FID.

python -m pixel_diffusion.generate --model runs/main/step_0240000.pt --guide runs/guide/step_0020000.pt \
    --num 50000 --out samples/ --fid
"""
import argparse
import os
import tempfile

import torch

from .data import load_cifar10_train, load_model, save_pngs
from .edm import autoguided, sample


def generate(denoise, num, batch_size=200, seed=0, device="cpu", **sampler):
    """Yield batches of images in [-1, 1]."""
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    for start in range(0, num, batch_size):
        noise = torch.randn(min(batch_size, num - start), 3, 32, 32, generator=generator).to(device)
        yield sample(denoise, noise, **sampler)


def fid_against_train(folder, data, device):
    from pytorch_fid.fid_score import calculate_fid_given_paths
    with tempfile.TemporaryDirectory() as real:
        save_pngs(load_cifar10_train(data), real)
        return calculate_fid_given_paths([folder, real], 100, device, 2048)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--guide")
    p.add_argument("--weight", type=float, default=0.2, help="autoguidance weight")
    p.add_argument("--steps", type=int, default=18)
    p.add_argument("--restarts", type=int, default=2)
    p.add_argument("--num", type=int, default=50000)
    p.add_argument("--batch-size", type=int, default=200)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--out", required=True)
    p.add_argument("--data", default="data")
    p.add_argument("--fid", action="store_true", help="compute FID against the 50,000 training images")
    a = p.parse_args()

    if os.path.isdir(a.out) and os.listdir(a.out):
        p.error(f"{a.out} is not empty; old images would distort the FID")
    device, done = "cuda" if torch.cuda.is_available() else "cpu", 0
    denoise = autoguided(load_model(a.model, device), load_model(a.guide, device) if a.guide else None, a.weight)
    for images in generate(denoise, a.num, a.batch_size, a.seed, device, steps=a.steps, restarts=a.restarts):
        save_pngs(images, a.out, done)
        done += len(images)
    print(f"wrote {done} images to {a.out}")
    if a.fid:
        print(f"FID-{done // 1000}k {fid_against_train(a.out, a.data, device):.3f}")


if __name__ == "__main__":
    main()
