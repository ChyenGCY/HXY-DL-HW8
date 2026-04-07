"""
DDPM-style linear beta schedule and posterior terms for discrete-time diffusion.

Notation follows Ho et al., "Denoising Diffusion Probabilistic Models" (2020).
Schedule construction and posterior formulas are adapted from the homework
`hw8_task2.py` helper and standard DDPM references; cite DLStudio course
diffusion materials where applicable.

This module exposes :func:`compute_noise_schedule` for autograder import.
Do not run side effects at import time; optional demos live under ``__main__``.
"""

from __future__ import annotations

import argparse
import glob
import os
from typing import Dict, Sequence

import numpy as np


def compute_noise_schedule(
    num_timesteps: int = 1000,
    beta_start: float = 0.0001,
    beta_end: float = 0.02,
) -> Dict[str, np.ndarray]:
    """
    Compute linear noise schedule and derived tensors used in forward/reverse diffusion.

    Parameters
    ----------
    num_timesteps
        Number of diffusion steps T (default 1000 per assignment).
    beta_start, beta_end
        Endpoints for ``np.linspace`` beta schedule (defaults match autograder).

    Returns
    -------
    dict
        Keys: ``betas``, ``alphas``, ``alphas_cumprod``, ``sqrt_alphas_cumprod``,
        ``sqrt_one_minus_alphas_cumprod``, ``posterior_variance``,
        ``posterior_mean_coef1``, ``posterior_mean_coef2``. All values are 1D
        ``numpy.ndarray`` of shape ``(num_timesteps,)``.
    """
    betas = np.linspace(beta_start, beta_end, num_timesteps, dtype=np.float64)
    alphas = 1.0 - betas
    alphas_cumprod = np.cumprod(alphas, axis=0)
    alphas_cumprod_prev = np.append(1.0, alphas_cumprod[:-1])

    sqrt_alphas_cumprod = np.sqrt(alphas_cumprod)
    sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - alphas_cumprod)

    # Posterior q(x_{t-1} | x_t, x_0) — variance and mean coefficients
    posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
    posterior_mean_coef1 = betas * np.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)
    posterior_mean_coef2 = (1.0 - alphas_cumprod_prev) * np.sqrt(alphas) / (1.0 - alphas_cumprod)

    return {
        "betas": betas,
        "alphas": alphas,
        "alphas_cumprod": alphas_cumprod,
        "sqrt_alphas_cumprod": sqrt_alphas_cumprod,
        "sqrt_one_minus_alphas_cumprod": sqrt_one_minus_alphas_cumprod,
        "posterior_variance": posterior_variance,
        "posterior_mean_coef1": posterior_mean_coef1,
        "posterior_mean_coef2": posterior_mean_coef2,
    }


def _sample_xt_from_x0(
    x0: np.ndarray, t: int, sched: Dict[str, np.ndarray], rng: np.random.Generator
) -> np.ndarray:
    """Single forward step: x_t = sqrt(alpha_bar_t) x_0 + sqrt(1-alpha_bar_t) epsilon."""
    eps = rng.standard_normal(size=x0.shape).astype(np.float32)
    c1 = float(sched["sqrt_alphas_cumprod"][t])
    c2 = float(sched["sqrt_one_minus_alphas_cumprod"][t])
    xt = c1 * x0 + c2 * eps
    return np.clip(xt, -1.0, 1.0)


def _pil_to_x0(pil_img) -> np.ndarray:
    """RGB image to ``[-1, 1]`` float CHW."""
    arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
    return np.transpose(arr, (2, 0, 1))


def _x_to_uint8_hwc(x_chw: np.ndarray) -> np.ndarray:
    arr = np.transpose(x_chw, (1, 2, 0))
    arr = ((arr + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    return arr


def plot_schedule_curves(sched: Dict[str, np.ndarray], out_path: str) -> int:
    """
    Plot ``alphas_cumprod`` and related roots; save figure. Returns timestep index
    where noise RMS exceeds signal RMS (sqrt(1-a) > sqrt(a)).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    alpha_bar = sched["alphas_cumprod"]
    sqrt_alpha_bar = sched["sqrt_alphas_cumprod"]
    sqrt_one_minus = sched["sqrt_one_minus_alphas_cumprod"]

    dominance_idx = int(np.argmax(sqrt_one_minus > sqrt_alpha_bar))
    if not np.any(sqrt_one_minus > sqrt_alpha_bar):
        dominance_idx = len(alpha_bar) - 1

    plt.figure(figsize=(10, 5))
    plt.plot(alpha_bar, label=r"$\bar{\alpha}_t$")
    plt.plot(sqrt_alpha_bar, label=r"$\sqrt{\bar{\alpha}_t}$")
    plt.plot(sqrt_one_minus, label=r"$\sqrt{1-\bar{\alpha}_t}$")
    plt.axvline(
        dominance_idx,
        color="k",
        linestyle="--",
        linewidth=1,
        label=f"noise>signal @ t={dominance_idx}",
    )
    plt.xlabel("timestep t")
    plt.ylabel("value")
    plt.title("Diffusion schedule curves")
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
    return dominance_idx


def visualize_forward_diffusion(
    image_path: str,
    out_path: str,
    timesteps: Sequence[int] = (0, 50, 100, 250, 500, 750, 999),
    seed: int = 0,
) -> None:
    """Visualize forward noising of one image at selected timesteps."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    sched = compute_noise_schedule()
    pil_img = Image.open(image_path).convert("RGB").resize((64, 64), Image.Resampling.LANCZOS)
    x0 = _pil_to_x0(pil_img)

    rng = np.random.default_rng(seed)
    imgs = []
    for t in timesteps:
        xt = _sample_xt_from_x0(x0, int(t), sched, rng)
        imgs.append(_x_to_uint8_hwc(xt))

    fig, axes = plt.subplots(1, len(timesteps), figsize=(3 * len(timesteps), 3.2))
    for ax, im, t in zip(axes, imgs, timesteps):
        ax.imshow(im)
        ax.axis("off")
        ax.set_title(f"t={t}", fontsize=10)
    fig.suptitle("Forward diffusion: same image at selected timesteps", fontsize=11)
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def _load_first_image_recursive(root: str) -> str:
    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.JPG", "*.PNG")
    files: list[str] = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(root, "**", ext), recursive=True))
    files = sorted(set(files))
    if not files:
        raise FileNotFoundError(f"No images found under: {root}")
    return files[0]


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Noise schedule plots and forward diffusion demo")
    p.add_argument(
        "command",
        choices=("schedule", "forward"),
        help="schedule: save curve plot + npz; forward: 7-step visualization",
    )
    p.add_argument("--out_dir", type=str, default="./outputs/task2")
    p.add_argument("--image_path", type=str, default=None)
    p.add_argument(
        "--image_root",
        type=str,
        default="./data",
        help="Folder with sample images for forward-diffusion demo (recursive search)",
    )
    return p


if __name__ == "__main__":
    args = _build_parser().parse_args()
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    if args.command == "schedule":
        sched = compute_noise_schedule()
        np.savez(os.path.join(out_dir, "noise_schedule_values.npz"), **sched)
        dominance_t = plot_schedule_curves(sched, os.path.join(out_dir, "noise_schedule_curves.png"))
        with open(os.path.join(out_dir, "noise_schedule_notes.txt"), "w", encoding="utf-8") as f:
            f.write(
                f"Noise RMS exceeds signal RMS around timestep t={dominance_t} "
                f"(sqrt(1-alpha_bar_t) > sqrt(alpha_bar_t)).\n"
            )
        print(f"Saved schedule outputs to {out_dir}")

    elif args.command == "forward":
        image_path = args.image_path or _load_first_image_recursive(args.image_root)
        visualize_forward_diffusion(
            image_path=image_path,
            out_path=os.path.join(out_dir, "forward_diffusion_7_timesteps.png"),
        )
        print(f"Forward diffusion visualization saved in {out_dir}")
