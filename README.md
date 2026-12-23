# CIFAR-10 Pixel Diffusion: FID 1.86 without class labels

An unconditional diffusion model that generates 32×32 images directly in pixel space. Two sampling techniques, a
deliberately weak guide model and a short "restart" near the end, improve FID without retraining the main model.

![Unselected samples from the final model](assets/samples.png)

*The first 80 samples of one random seed, not selected.*

## Results

FID on 50,000 generated images against the 50,000 CIFAR-10 training images (`pytorch-fid`). Lower is better.

| Model | Training | FID-50k |
|---|---|---|
| **This work: 57.5M UNet, autoguidance + Restart** | 240k steps | **1.86** |
| This work, earlier snapshot | 220k steps | 1.96 |
| EDM (Karras et al., 2022), unconditional | published | 1.97 |

EDM reaches 1.97 with 35 network evaluations per image and no guidance. This work uses 49 evaluations of the main model
and 49 of a smaller guide, so the comparison is not at equal cost.

### What each sampling step adds

FID on 10,000 samples from an intermediate snapshot (150k steps). These values are always higher than FID-50k.

| Sampler | FID-10k |
|---|---|
| 18 Heun steps | 5.05 |
| + autoguidance | 4.21 |
| + autoguidance and Restart | **4.01** |

The final 240k snapshot scores 3.88 with the same sampler.

## Status of this code

This repository is a **clean rewrite** of the research code that produced the results.

- **Sampler: checked.** With the original weights it scores FID-10k 3.882, against 3.883 for
  the original code (same seed).
- **Training: not yet repeated from scratch** with this version. It passes the unit tests, and its networks are slightly
  larger than the originals (60.9M against 57.5M, and 9.6M against 8.7M for the guide).
- **Weights:** not included.

## How it works

1. **Pixels in, pixels out.** A 1×1 convolution maps RGB to 10 channels, a UNet processes them at full resolution, and
   another 1×1 convolution maps back. Nothing is compressed, so there is no decoder to limit quality.
2. **EDM training.** Standard EDM preconditioning and loss, with horizontal flips as the only augmentation.
3. **Autoguidance.** The prediction is moved away from a weaker model: `D + w (D − D_guide)`. The guide has 8.7M
   parameters and only 20k training steps. No labels are needed.
4. **Restart sampling.** At noise level 0.06, fresh noise lifts the sample back to 0.30 and that stretch is solved again,
   twice.

## What I learned

![Training curve](assets/training_curve.png)

- **More training was not better.** FID without guidance was best at 240k steps (4.74) and rose to 5.30 by 340k, so I
  stopped the 400k-step run early. With 50,000 images, a model this size overfits.
- **A weaker guide works better.** A guide trained for 20k steps with weight 0.2 lowered FID from 5.05 to 4.21. Guides
  trained for 70k or 150k steps with weights of 1 or 2 made it worse.
- **More restarts did not help.** Two gave 4.01 and four gave 4.05.
- **Discriminator guidance did not help.** FID went from 5.50 to 5.57. The discriminator was only 56% accurate, so it
  had little to teach.

The numbers are in [`results/`](results).

## Usage

```bash
pip install -r requirements.txt
python -m pytest tests                                   # CPU, about 10 seconds, no download

python -m pixel_diffusion.train --preset main  --out runs/main
python -m pixel_diffusion.train --preset guide --out runs/guide

python -m pixel_diffusion.generate --model runs/main/step_0240000.pt --guide runs/guide/step_0020000.pt \
       --num 50000 --out samples/ --fid
```

CIFAR-10 is downloaded automatically. The original main run took about 27 hours on four RTX A4000 GPUs. This version
trains on one GPU, splitting each batch to fit in memory, so expect it to take several times longer.

## Repository layout

```
pixel_diffusion/
  unet.py       UNet backbone
  edm.py        denoiser, loss, autoguidance and Restart sampler
  data.py       CIFAR-10 loading, weight averaging, checkpoints
  train.py      training for the main model and the guide
  generate.py   sampling and FID
results/        reported numbers as CSV
tests/          CPU tests
```

## Training settings

| | Main model | Guide |
|---|---|---|
| Base channels, blocks per level | 128, 4 | 64, 2 |
| Channel multipliers, attention | (2, 2, 2), at 16×16 | (2, 2, 2), at 16×16 |
| Snapshot used | 240k steps | 20k steps |
| Learning rate | 5e-4, 10k warm-up, cosine decay from 200k | 5e-4, 10k warm-up |

Both use batch size 256, dropout 0.13, Adam, gradient clipping at 1 and weight averaging with a 500k-image half-life.

## Limitations

- The snapshot and sampler settings were chosen using FID against the same training images, on 10,000-sample sweeps.
- The final score comes from one set of 50,000 samples (two seeds of 25,000), so it has no error bar.
- One dataset at low resolution.

## Author and acknowledgements

**Rounak Mazumder**, M.Sc. Computing Science, University of Alberta. Course project for MM 811.

- The idea of widening the input to 10 channels was suggested by the course supervisor.
- Claude (Anthropic) was used as an assistant to write and debug code, run experiments and draft documentation.

## References

- Karras et al., *Elucidating the Design Space of Diffusion-Based Generative Models* (EDM), 2022
- Karras et al., *Guiding a Diffusion Model with a Bad Version of Itself* (autoguidance), 2024
- Xu et al., *Restart Sampling for Improving Generative Processes*, 2023
- Kim et al., *Refining Generative Process with Discriminator Guidance in Score-based Diffusion Models*, 2023
