# Homework 8 — Code submission

This folder contains the course **code deliverables**: diffusion noise schedule, CelebA DCGAN, FID evaluation, Stable Diffusion experiments, and inpainting.

## Compute setup

- **GPU:** NVIDIA GPU with CUDA strongly recommended for `gan.py`, `fid_eval.py`, `run_stable_diffusion.py`, and `inpainting.py`. CPU runs are possible but slow (especially Stable Diffusion).
- **Python:** 3.10+ recommended.
- **Environment:**

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt
```

## Model downloads

| Component | Source | Notes |
|-----------|--------|--------|
| **Stable Diffusion v1.5** | `runwayml/stable-diffusion-v1-5` | Downloaded automatically by Hugging Face on first use (~4–5 GB). |
| **SD Inpainting** | `runwayml/stable-diffusion-inpainting` | First inpainting run downloads another ~4–5 GB. |
| **pytorch-fid Inception weights** | Downloaded by `pytorch-fid` on first FID run | Cached under `~/.cache/torch/hub/checkpoints/`. |
| **CelebA / GAN training** | Local dataset folder | Point `--celeba_root` at your unpacked CelebA-64 images. |
| **DLStudio diffusion (optional)** | Not in this bundle | Only needed if you extend scripts with DLStudio `GenerativeDiffusion`. |

**Hugging Face:** Ensure you can reach `huggingface.co`. If your cluster is offline, pre-download models on a networked machine and set `HF_HOME` / cache paths accordingly.

**CUDA:** Install a PyTorch build matching your CUDA driver from [pytorch.org](https://pytorch.org).

## File layout and autograder

The autograder imports:

```python
from noise_schedule import compute_noise_schedule
```

So the module file must be named **`noise_schedule.py`** (underscores; valid Python module name). If your submission must be a single flat zip, place **`noise_schedule.py` at the root** of the archive alongside the other `.py` files. The function signature must be exactly:

```python
def compute_noise_schedule(
    num_timesteps: int = 1000,
    beta_start: float = 0.0001,
    beta_end: float = 0.02,
) -> dict:
    ...
```

Do not execute scripts at import time; optional CLIs are under `if __name__ == "__main__":`.

## Scripts overview

| File | Purpose |
|------|---------|
| `noise_schedule.py` | `compute_noise_schedule()` (DDPM linear betas + posterior terms). Optional CLI: `schedule` / `forward` demos. |
| `gan.py` | `CelebA64Generator`, `CelebA64Discriminator`, `train_dcgan`, `save_gan_images`. CLI: `train`, `save_images`. |
| `fid_eval.py` | `compute_fid_gan_and_diffusion()` and CLI comparing real vs `gan_*.png` vs `diff_*.png`. |
| `run_stable_diffusion.py` | Text-to-face grid, guidance sweep, inference-steps sweep. CLI: `text`, `sweeps`, `all`. |
| `inpainting.py` | Four inpainting experiments; CLI `--celeba_root`, `--out_dir`. |

## Example commands

From this directory (after installing deps and placing data):

```bash
# Noise schedule curves + forward diffusion figure (needs a sample image under --image_root)
python noise_schedule.py schedule --out_dir ./outputs/task2
python noise_schedule.py forward --out_dir ./outputs/task2 --image_root /path/to/images

# Train GAN (CelebA folder with JPG/PNG)
python gan.py train --celeba_root ./celeba_dataset_64x64 --out_dir ./outputs/gan --epochs 50 --batch_size 32

# Export 1024 images for FID
python gan.py save_images --generator_ckpt ./outputs/gan/generator.pt --out_dir ./outputs/gan_png --num_images 1024

# FID (real training set vs GAN vs diffusion PNG folders)
python fid_eval.py --real_dir ./celeba_dataset_64x64 --gan_dir ./outputs/gan_png --diffusion_dir ./outputs/diffusion/png

# Stable Diffusion (downloads weights on first run)
python run_stable_diffusion.py all --out_dir ./outputs/sd

# Inpainting
python inpainting.py --celeba_root ./celeba_dataset_64x64 --out_dir ./outputs/inpaint
```

## Citations / attribution

- **DCGAN / `weights_init` / architecture patterns:** Inspired by DLStudio `AdversarialLearning` and Radford et al., *Unsupervised Representation Learning with Deep Convolutional GANs*.
- **Noise schedule:** DDPM-style linear betas (Ho et al., 2020); implementation aligned with homework `hw8_task2.py`.
- **Stable Diffusion:** Hugging Face `diffusers` pipelines for `runwayml/stable-diffusion-v1-5` and inpainting variant.

## Troubleshooting

- **`ModuleNotFoundError` (diffusers / transformers):** Run `pip install -r requirements.txt`.
- **CUDA OOM:** Reduce batch size in `gan.py` / `fid_eval.py`, or use `--batch_size` where supported; for SD, close other GPU jobs.
- **FID slow on CPU:** Expect long runtime; use GPU if available.
