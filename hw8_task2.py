#!/usr/bin/env python3
"""
Homework 8 — Task 2: Denoising Diffusion warm-up on PurdueShapes5GAN.

This script covers:
  - 3.2.2: noise schedule implementation + plots + forward diffusion visualization.
  - 3.2.3: helper utilities to run DLStudio diffusion training/generation and
           visualize outputs/checkpoints.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def compute_noise_schedule(
    num_timesteps: int = 1000,
    beta_start: float = 0.0001,
    beta_end: float = 0.02,
) -> Dict[str, np.ndarray]:
    """
    Compute diffusion alpha-beta quantities (Slides 169-171 style).

    Returns dict keys:
      'betas', 'alphas', 'alphas_cumprod', 'sqrt_alphas_cumprod',
      'sqrt_one_minus_alphas_cumprod', 'posterior_variance',
      'posterior_mean_coef1', 'posterior_mean_coef2'
    """
    betas = np.linspace(beta_start, beta_end, num_timesteps, dtype=np.float64)
    alphas = 1.0 - betas
    alphas_cumprod = np.cumprod(alphas, axis=0)
    alphas_cumprod_prev = np.append(1.0, alphas_cumprod[:-1])

    sqrt_alphas_cumprod = np.sqrt(alphas_cumprod)
    sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - alphas_cumprod)

    # q(x_{t-1} | x_t, x_0) posterior terms
    posterior_variance = (
        betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
    )
    posterior_mean_coef1 = (
        betas * np.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)
    )
    posterior_mean_coef2 = (
        (1.0 - alphas_cumprod_prev) * np.sqrt(alphas) / (1.0 - alphas_cumprod)
    )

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
    """Eq (72): x_t = sqrt(alpha_bar_t) x_0 + sqrt(1-alpha_bar_t) eps."""
    eps = rng.standard_normal(size=x0.shape).astype(np.float32)
    c1 = float(sched["sqrt_alphas_cumprod"][t])
    c2 = float(sched["sqrt_one_minus_alphas_cumprod"][t])
    xt = c1 * x0 + c2 * eps
    return np.clip(xt, -1.0, 1.0)


def _load_first_image_recursive(root: str) -> str:
    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.JPG", "*.PNG")
    files: List[str] = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(root, "**", ext), recursive=True))
    files = sorted(set(files))
    if not files:
        raise FileNotFoundError(f"No images found under: {root}")
    return files[0]


def _pil_to_x0(pil_img: Image.Image) -> np.ndarray:
    """Convert RGB uint8 image to normalized float [-1,1], CHW."""
    arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
    return np.transpose(arr, (2, 0, 1))


def _x_to_uint8_hwc(x_chw: np.ndarray) -> np.ndarray:
    arr = np.transpose(x_chw, (1, 2, 0))
    arr = ((arr + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    return arr


def plot_schedule_curves(sched: Dict[str, np.ndarray], out_path: str) -> int:
    """Plot alpha_bar_t, sqrt(alpha_bar_t), sqrt(1-alpha_bar_t). Return dominance timestep."""
    alpha_bar = sched["alphas_cumprod"]
    sqrt_alpha_bar = sched["sqrt_alphas_cumprod"]
    sqrt_one_minus = sched["sqrt_one_minus_alphas_cumprod"]

    # "Noise dominates signal" when sqrt(1-alpha_bar_t) > sqrt(alpha_bar_t)
    # i.e. alpha_bar_t < 0.5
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
    plt.title("Diffusion Schedule Curves")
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
    """Visualize forward q-chain noising on one image at selected timesteps."""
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
    fig.suptitle("Forward Diffusion: same image at selected timesteps", fontsize=11)
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def run_dlstudio_training_until(
    examples_diffusion_dir: str,
    target_iteration: int = 40000,
    log_path: str | None = None,
) -> None:
    """
    Run DLStudio ExamplesDiffusion/RunCodeForDiffusion.py and stop after target checkpoint.

    Notes:
    - DLStudio run_code_for_training() loops forever; this wrapper terminates once it sees
      "Saving checkpoint at training iteration: <target_iteration>" in stdout.
    - Make sure RunCodeForDiffusion.py has correct data_dir and save_interval.
    """
    examples_dir = os.path.abspath(examples_diffusion_dir)
    script = os.path.join(examples_dir, "RunCodeForDiffusion.py")
    if not os.path.isfile(script):
        raise FileNotFoundError(f"Missing script: {script}")

    os.makedirs(os.path.dirname(os.path.abspath(log_path)) if log_path else examples_dir, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    cmd = [sys.executable, script]
    results_dir = os.path.join(examples_dir, "RESULTS")
    target_ckpt_pattern = os.path.join(results_dir, f"*_{target_iteration:06d}.pt")

    def _target_ckpt_exists() -> bool:
        return len(glob.glob(target_ckpt_pattern)) > 0

    proc = subprocess.Popen(
        cmd,
        cwd=examples_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    pattern = re.compile(r"Saving checkpoint at training iteration:\s*(\d+)")
    reached = False

    log_fh = open(log_path, "w", encoding="utf-8") if log_path else None
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="")
            if log_fh is not None:
                log_fh.write(line)
            m = pattern.search(line)
            if m and int(m.group(1)) >= target_iteration + 100:
                reached = True
                break
    finally:
        if reached and proc.poll() is None:
            # The log line can appear slightly before checkpoint file flush.
            # Wait briefly so we do not terminate before the .pt lands on disk.
            wait_deadline = time.time() + 180.0
            while time.time() < wait_deadline:
                if _target_ckpt_exists():
                    break
                time.sleep(1.0)
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
        if log_fh is not None:
            log_fh.close()


def parse_training_loss_from_log(log_path: str, out_plot: str) -> None:
    """
    Parse TRAINING ITERATION and mse_loss from DLStudio log and save curve.
    """
    if not os.path.isfile(log_path):
        raise FileNotFoundError(log_path)
    with open(log_path, "r", encoding="utf-8") as f:
        text = f.read()

    iters = [int(x) for x in re.findall(r"TRAINING ITERATION\s*:\s*(\d+)", text)]
    mse = [float(x) for x in re.findall(r"mse_loss\s*:\s*([0-9eE.+-]+)", text)]
    n = min(len(iters), len(mse))
    if n == 0:
        raise ValueError("Could not parse iteration/mse_loss from log.")
    iters = iters[:n]
    mse = mse[:n]

    plt.figure(figsize=(8, 4.5))
    plt.plot(iters, mse, marker="o", linewidth=1.2)
    plt.xlabel("training iteration")
    plt.ylabel("mse_loss")
    plt.title("DLStudio diffusion training loss")
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_plot)), exist_ok=True)
    plt.savefig(out_plot, dpi=150)
    plt.close()


def generate_samples_from_checkpoint(
    examples_diffusion_dir: str,
    checkpoint_path: str,
    copy_npz_to: str | None = None,
) -> str:
    """
    Run GenerateNewImageSamples.py for one checkpoint and return output npz path.
    """
    examples_dir = os.path.abspath(examples_diffusion_dir)
    gen_script = os.path.join(examples_dir, "GenerateNewImageSamples.py")
    if not os.path.isfile(gen_script):
        raise FileNotFoundError(f"Missing script: {gen_script}")
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

    cmd = [sys.executable, gen_script, "--model_path", os.path.abspath(checkpoint_path)]
    subprocess.run(cmd, cwd=examples_dir, check=True)

    results_dir = os.path.join(examples_dir, "RESULTS")
    npzs = sorted(glob.glob(os.path.join(results_dir, "samples_*x64x64x3.npz")))
    if not npzs:
        raise FileNotFoundError("No generated samples npz found in RESULTS/")
    latest = npzs[-1]
    if copy_npz_to is not None:
        os.makedirs(os.path.dirname(os.path.abspath(copy_npz_to)), exist_ok=True)
        shutil.copy2(latest, copy_npz_to)
        return os.path.abspath(copy_npz_to)
    return latest


def _load_npz_images(npz_path: str) -> np.ndarray:
    data = np.load(npz_path)
    # DLStudio saves with default key arr_0
    arr = data["arr_0"]
    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)
    return arr


def save_grid_from_npz(npz_path: str, out_path: str, n_images: int = 16, nrow: int = 4) -> None:
    arr = _load_npz_images(npz_path)[:n_images]
    if arr.shape[0] == 0:
        raise ValueError(f"Empty npz array: {npz_path}")
    fig_rows = int(np.ceil(len(arr) / nrow))
    fig, axes = plt.subplots(fig_rows, nrow, figsize=(3 * nrow, 3 * fig_rows))
    axes = np.atleast_1d(axes).ravel()
    for i, ax in enumerate(axes):
        ax.axis("off")
        if i < len(arr):
            ax.imshow(arr[i])
    title = Path(npz_path).name
    fig.suptitle(f"Generated samples from {title}", fontsize=10)
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def save_real_vs_generated(
    real_image_root: str,
    generated_npz: str,
    out_path: str,
    n_images: int = 16,
) -> None:
    """Side-by-side collage: real PurdueShapes images vs generated diffusion images."""
    gen = _load_npz_images(generated_npz)[:n_images]
    real_paths: List[str] = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.JPG"):
        real_paths.extend(glob.glob(os.path.join(real_image_root, "**", ext), recursive=True))
    real_paths = sorted(set(real_paths))[:n_images]
    if len(real_paths) < n_images:
        raise FileNotFoundError(
            f"Need at least {n_images} real images under {real_image_root}; found {len(real_paths)}"
        )
    real_imgs = [
        np.asarray(
            Image.open(p).convert("RGB").resize((64, 64), Image.Resampling.LANCZOS),
            dtype=np.uint8,
        )
        for p in real_paths
    ]

    fig, axes = plt.subplots(2, n_images, figsize=(2 * n_images, 4.5))
    for i in range(n_images):
        axes[0, i].imshow(real_imgs[i])
        axes[0, i].axis("off")
        axes[1, i].imshow(gen[i])
        axes[1, i].axis("off")
    axes[0, 0].set_ylabel("Real", fontsize=10)
    axes[1, 0].set_ylabel("Generated", fontsize=10)
    plt.suptitle("PurdueShapes5GAN: Real vs Diffusion-generated", fontsize=11)
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="HW8 Task 2 helper")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("schedule", help="Compute schedule + plot curves")
    s.add_argument("--out_dir", type=str, default="./outputs/task2")

    f = sub.add_parser("forward", help="Forward diffusion visualization at 7 timesteps")
    f.add_argument("--image_path", type=str, default=None)
    f.add_argument("--image_root", type=str, default="./DLStudio-2.5.6/ExamplesDiffusion/dataGAN")
    f.add_argument("--out_dir", type=str, default="./outputs/task2")

    tr = sub.add_parser("train_until", help="Run DLStudio training until checkpoint iteration")
    tr.add_argument("--examples_dir", type=str, default="./DLStudio-2.5.6/ExamplesDiffusion")
    tr.add_argument("--target_iter", type=int, default=40000)
    tr.add_argument("--log_path", type=str, default="./outputs/task2/diffusion_training.log")

    pl = sub.add_parser("plot_loss", help="Parse DLStudio log to training loss curve")
    pl.add_argument("--log_path", type=str, default="./outputs/task2/diffusion_training.log")
    pl.add_argument("--out_path", type=str, default="./outputs/task2/diffusion_training_loss.png")

    ge = sub.add_parser("generate", help="Generate samples from checkpoint (DLStudio script)")
    ge.add_argument("--examples_dir", type=str, default="./DLStudio-2.5.6/ExamplesDiffusion")
    ge.add_argument("--checkpoint", type=str, required=True)
    ge.add_argument("--copy_npz_to", type=str, default=None)

    g = sub.add_parser("grid", help="Create image grid from npz")
    g.add_argument("--npz_path", type=str, required=True)
    g.add_argument("--out_path", type=str, required=True)

    rv = sub.add_parser("real_vs_gen", help="Side-by-side real and generated")
    rv.add_argument("--real_root", type=str, required=True)
    rv.add_argument("--npz_path", type=str, required=True)
    rv.add_argument("--out_path", type=str, required=True)

    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv if argv is not None else sys.argv[1:])

    if args.command == "schedule":
        out_dir = os.path.abspath(args.out_dir)
        os.makedirs(out_dir, exist_ok=True)
        sched = compute_noise_schedule()
        np.savez(os.path.join(out_dir, "noise_schedule_values.npz"), **sched)
        dominance_t = plot_schedule_curves(sched, os.path.join(out_dir, "noise_schedule_curves.png"))
        with open(os.path.join(out_dir, "noise_schedule_notes.txt"), "w", encoding="utf-8") as f:
            f.write(
                f"Noise starts to dominate signal around timestep t={dominance_t} "
                "(where sqrt(1-alpha_bar_t) exceeds sqrt(alpha_bar_t)).\n"
            )
        print(f"Saved schedule outputs to {out_dir}")

    elif args.command == "forward":
        out_dir = os.path.abspath(args.out_dir)
        os.makedirs(out_dir, exist_ok=True)
        image_path = args.image_path or _load_first_image_recursive(args.image_root)
        visualize_forward_diffusion(
            image_path=image_path,
            out_path=os.path.join(out_dir, "forward_diffusion_7_timesteps.png"),
        )
        print(f"Forward diffusion visualization saved in {out_dir}")

    elif args.command == "train_until":
        run_dlstudio_training_until(
            examples_diffusion_dir=args.examples_dir,
            target_iteration=args.target_iter,
            log_path=args.log_path,
        )

    elif args.command == "plot_loss":
        parse_training_loss_from_log(args.log_path, args.out_path)
        print(f"Saved loss plot: {args.out_path}")

    elif args.command == "generate":
        npz = generate_samples_from_checkpoint(
            examples_diffusion_dir=args.examples_dir,
            checkpoint_path=args.checkpoint,
            copy_npz_to=args.copy_npz_to,
        )
        print(f"Generated npz: {npz}")

    elif args.command == "grid":
        save_grid_from_npz(args.npz_path, args.out_path)
        print(f"Saved grid: {args.out_path}")

    elif args.command == "real_vs_gen":
        save_real_vs_generated(args.real_root, args.npz_path, args.out_path)
        print(f"Saved comparison: {args.out_path}")


if __name__ == "__main__":
    main()
