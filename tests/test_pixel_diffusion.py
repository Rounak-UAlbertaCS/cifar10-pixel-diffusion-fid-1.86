"""CPU tests on tiny random data. They check behaviour, not image quality, and download nothing."""
import torch

from pixel_diffusion.data import EMA, cosine_lr, load_model, save_model
from pixel_diffusion.edm import Denoiser, autoguided, sample
from pixel_diffusion.generate import generate
from pixel_diffusion.train import PRESETS, train_step

TINY = dict(resolution=32, channels=32, channel_mult=(1, 1), num_blocks=1, attention_resolutions=(16,), dropout=0.0)


def test_model_sizes():
    size = {k: sum(p.numel() for p in Denoiser(**v["model"]).parameters()) / 1e6 for k, v in PRESETS.items()}
    print(size)
    assert 45 < size["main"] < 70 and 7 < size["guide"] < 11


def test_training_reduces_loss_and_checkpoint_round_trips(tmp_path):
    torch.manual_seed(0)
    model, data = Denoiser(**TINY), torch.full((16, 3, 32, 32), 0.5)
    ema, optimizer = EMA(model, 16, half_life=100), torch.optim.Adam(model.parameters())
    losses = [train_step(model, optimizer, ema, data, 2e-3, micro_batch=8) for _ in range(40)]
    assert sum(losses[-8:]) < 0.5 * sum(losses[:8])
    save_model(tmp_path / "m.pt", ema.model)
    x = torch.randn(2, 3, 32, 32)
    assert torch.allclose(load_model(tmp_path / "m.pt")(x, 1.0), ema.model(x, 1.0), atol=1e-6)


def test_autoguidance_formula():
    model, guide = (lambda x, s: x * 0 + 3.0), (lambda x, s: x * 0 + 1.0)
    assert abs(autoguided(model, guide, 0.2)(torch.zeros(1), 1.0).item() - 3.4) < 1e-6


def test_sampler_recovers_a_point_and_counts_network_calls():
    target, calls = torch.full((1, 3, 32, 32), 0.3), []

    def denoise(x, sigma):
        calls.append(float(sigma))
        return target

    noise = torch.randn(1, 3, 32, 32)
    assert torch.allclose(sample(denoise, noise, restarts=0), target, atol=1e-5)
    assert len(calls) == 35                                  # 18 Heun steps, the last one Euler
    calls.clear()
    assert torch.allclose(sample(denoise, noise, restarts=2), target, atol=1e-5)
    assert len(calls) == 49                                  # one extra step at the pivot (2) + 2 restarts x 3 steps x 2


def test_sampler_matches_a_gaussian():
    """For data ~ N(0, 0.5^2) the ideal denoiser is known, so samples must have that spread."""
    torch.manual_seed(0)
    out = sample(lambda x, s: x * 0.25 / (0.25 + s ** 2), torch.randn(16, 3, 32, 32))
    assert abs(out.std().item() - 0.5) < 0.02


def test_generation_is_repeatable():
    def denoise(x, s):
        return x * 0.25 / (0.25 + s ** 2)
    first, second = (torch.cat(list(generate(denoise, 5, batch_size=2, seed=3))) for _ in range(2))
    assert first.shape == (5, 3, 32, 32) and torch.equal(first, second)


def test_learning_rate_schedule():
    args = dict(total=400, base=1.0, warmup=10, decay_start=200, floor=0.1)
    assert cosine_lr(5, **args) == 0.5 and cosine_lr(100, **args) == 1.0 and abs(cosine_lr(400, **args) - 0.1) < 1e-9
