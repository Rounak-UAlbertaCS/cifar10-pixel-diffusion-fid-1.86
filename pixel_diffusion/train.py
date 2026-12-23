"""Train the main model or its small guide.

python -m pixel_diffusion.train --preset main  --out runs/main
python -m pixel_diffusion.train --preset guide --out runs/guide

Training resumes from <out>/last.pt if that file exists.
"""
import argparse
import os

import torch

from .data import EMA, cosine_lr, load_cifar10_train, random_flip, save_model
from .edm import Denoiser, edm_loss

UNET = dict(resolution=32, channel_mult=(2, 2, 2), attention_resolutions=(16,), dropout=0.13)
PRESETS = {
    # `stop` is the snapshot used for the reported result; `total` sets the length of the learning-rate schedule
    "main": dict(model=dict(channels=128, num_blocks=4, **UNET), total=400_000, decay_start=200_000, stop=240_000),
    "guide": dict(model=dict(channels=64, num_blocks=2, **UNET), total=150_000, decay_start=100_000, stop=20_000),
}


def train_step(model, optimizer, ema, batch, lr, micro_batch=None):
    """One update. `micro_batch` splits the batch to save memory without changing its effective size."""
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for part in batch.split(micro_batch or len(batch)):
        loss = edm_loss(model, random_flip(part)) * len(part) / len(batch)
        loss.backward()
        total += loss.item()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    ema.update(model)
    return total


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=PRESETS, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--data", default="data")
    p.add_argument("--steps", type=int, help="stop after this many steps (default: the snapshot used in the results)")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--micro-batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--warmup", type=int, default=10_000)
    p.add_argument("--snapshot-every", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    preset, device = PRESETS[a.preset], "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    images = load_cifar10_train(a.data).to(device)
    model = Denoiser(**preset["model"]).to(device).train()
    print(f"parameters: {sum(q.numel() for q in model.parameters()) / 1e6:.1f}M")
    optimizer, ema, start = torch.optim.Adam(model.parameters(), lr=a.lr), EMA(model, a.batch_size), 0
    last = os.path.join(a.out, "last.pt")
    if os.path.exists(last):
        ck = torch.load(last, map_location=device, weights_only=True)
        model.load_state_dict(ck["model"])
        ema.model.load_state_dict(ck["ema"])
        optimizer.load_state_dict(ck["optimizer"])
        start = ck["step"]
        torch.manual_seed(a.seed + start)
        print(f"resumed at step {start}")

    running, stop = 0.0, a.steps or preset["stop"]
    for step in range(start + 1, stop + 1):
        batch = images[torch.randint(0, len(images), (a.batch_size,), device=device)]
        lr = cosine_lr(step, preset["total"], a.lr, a.warmup, preset["decay_start"])
        running += train_step(model, optimizer, ema, batch, lr, a.micro_batch)
        if step % 1000 == 0:
            print(f"step {step} loss {running / 1000:.4f}", flush=True)
            running = 0.0
        if step % a.snapshot_every == 0 or step == stop:
            save_model(os.path.join(a.out, f"step_{step:07d}.pt"), ema.model)
            torch.save({"model": model.state_dict(), "ema": ema.model.state_dict(),
                        "optimizer": optimizer.state_dict(), "step": step}, last)


if __name__ == "__main__":
    main()
