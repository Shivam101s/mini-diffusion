# mini-diffusion

![tests](https://github.com/Shivam101s/mini-diffusion/actions/workflows/tests.yml/badge.svg)

A from-scratch implementation of Denoising Diffusion Probabilistic Models
(DDPM), trained on CIFAR-10 on a single consumer GPU. No diffusers library,
no pretrained backbone — the UNet, the noise schedule, the training
objective, and both samplers are implemented directly in PyTorch.

I built this to work through the diffusion pipeline end to end at the
implementation level, the same class of model behind the generative video
work at [Valoi](https://github.com/Shivam101s).

## Method

**Forward process.** Data is destroyed by a fixed Markov chain that adds
Gaussian noise over `T` steps according to a variance schedule `beta_1..beta_T`:

```
q(x_t | x_0) = N(x_t; sqrt(alpha_bar_t) * x_0, (1 - alpha_bar_t) * I)
```

where `alpha_t = 1 - beta_t` and `alpha_bar_t = prod(alpha_1..alpha_t)`. This
has a closed form, so any `x_t` can be sampled directly from `x_0` without
simulating all `t` steps.

**Training objective.** Rather than predicting `x_0` directly, the model
predicts the noise `epsilon` that was added:

```
L = E[ || epsilon - epsilon_theta(x_t, t) ||^2 ]
```

This is the simplified objective from Ho et al. (2020) — it drops the
variational lower bound's loss weighting and just regresses the noise, which
in practice trains more stably and gives better sample quality.

**Reverse process / sampling.** Two samplers are implemented:

- **DDPM (ancestral)** — the full `T`-step stochastic reverse chain from the
  original paper. Highest quality, slowest (1000 network evaluations per
  sample).
- **DDIM** (Song et al., 2020) — a deterministic reverse process that
  reinterprets the same trained model over a strided subsequence of
  timesteps, cutting sampling to ~50 steps with comparable sample quality
  and no retraining required.

## Architecture

A UNet with sinusoidal timestep embeddings, GroupNorm + SiLU residual
blocks, self-attention at the 16x16 and 8x8 resolutions, and skip
connections between matching encoder/decoder resolutions — see
[`src/model.py`](src/model.py). Training tracks an EMA of the weights
([`src/ema.py`](src/ema.py)); sampling from the EMA weights gives visibly
cleaner output than the raw optimizer trajectory.

## Results

_Trained for 15,000 steps, batch size 128, on a single RTX 4070 Ti (~43 minutes)._

Sample quality over the course of training (DDIM, 50 steps, from the EMA
weights) — pure noise at step 1,000 to recognizable CIFAR-10 structure
(frogs, birds, horses, dogs) by step 15,000:

![Sample progression over training](assets/progression.png)

Loss curve — the sharp initial drop and long plateau are the expected shape
for this objective:

![Training loss curve](assets/loss_curve.png)

This isn't chasing SOTA FID — it's a single-GPU, bounded-compute run meant
to demonstrate the full pipeline working correctly end to end. The obvious
next steps for better sample quality: more training steps, a larger base
channel count, and classifier-free guidance for conditional generation.

The trained checkpoint (EMA + raw weights, ~74MB) is attached to the
[latest release](https://github.com/Shivam101s/mini-diffusion/releases/latest)
so you can run `sample.py` directly without retraining.

## Usage

```bash
pip install -r requirements.txt

# Train (downloads CIFAR-10 automatically on first run)
python train.py --steps 20000 --batch-size 128

# Sample from a checkpoint
python sample.py --checkpoint outputs/checkpoints/model_final.pt --ddim-steps 50

# Run the test suite
pytest tests/ -v
```

## License

MIT
