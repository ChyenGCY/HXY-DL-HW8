#!/usr/bin/env python3
"""
Stable Diffusion v1.5 — text-to-face, guidance-scale sweep, inference-steps sweep.

Uses HuggingFace ``diffusers`` (``runwayml/stable-diffusion-v1-5``).
GPU recommended; first run downloads several GB from HuggingFace Hub.

Examples::

    python run_stable_diffusion.py text --out_dir ./outputs/sd
    python run_stable_diffusion.py sweeps --out_dir ./outputs/sd
    python run_stable_diffusion.py all --out_dir ./outputs/sd
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

TEXT_PROMPTS: List[str] = [
    "portrait photo of a smiling young woman with brown hair",
    "portrait photo of an old man with a beard and glasses",
    "portrait photo of a woman with blonde hair and sunglasses",
    "portrait photo of a young man, serious expression, black hair",
    "watercolor painting of a woman's face, artistic style",
    "pencil sketch portrait of an elderly person",
]

SEEDS: Tuple[int, int] = (42, 123)

SWEEP_PROMPT_INDEX = 0
SWEEP_SEED = 42
GUIDANCE_SCALES: Tuple[float, ...] = (1.0, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0)
INFERENCE_STEPS_LIST: Tuple[int, ...] = (5, 10, 20, 30, 50, 75, 100)

SD_MODEL_ID = "runwayml/stable-diffusion-v1-5"


def get_device_dtype() -> Tuple[torch.device, torch.dtype]:
    """Use CUDA + float16 when available."""
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.float16
    print("Warning: CUDA not available — Stable Diffusion on CPU is very slow.", file=sys.stderr)
    return torch.device("cpu"), torch.float32


def load_text_pipe(device: torch.device, dtype: torch.dtype):
    """Load ``StableDiffusionPipeline`` from HuggingFace."""
    from diffusers import StableDiffusionPipeline

    pipe = StableDiffusionPipeline.from_pretrained(SD_MODEL_ID, torch_dtype=dtype)
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=False)
    if hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing()
    return pipe


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def run_text_to_face(out_dir: Path, device: torch.device, dtype: torch.dtype) -> None:
    """Six prompts × two seeds = 12 images and a 4×3 grid PNG."""
    out_dir = out_dir.resolve()
    img_dir = out_dir / "text_to_face"
    _ensure_dir(img_dir)

    pipe = load_text_pipe(device, dtype)
    images_for_grid: List[Tuple[Image.Image, str, int]] = []

    for pi, prompt in enumerate(TEXT_PROMPTS):
        for _sj, seed in enumerate(SEEDS):
            gen = torch.Generator(device=device).manual_seed(seed)
            out = pipe(
                prompt,
                num_inference_steps=50,
                guidance_scale=7.5,
                generator=gen,
            ).images[0]
            fname = f"prompt{pi:02d}_seed{seed}.png"
            out.save(img_dir / fname)
            images_for_grid.append((out, prompt, seed))

    fig, axes = plt.subplots(4, 3, figsize=(14, 18))
    for idx, (im, prompt, seed) in enumerate(images_for_grid):
        r, c = divmod(idx, 3)
        ax = axes[r][c]
        ax.imshow(np.asarray(im))
        ax.axis("off")
        short = prompt if len(prompt) < 55 else prompt[:52] + "…"
        ax.set_title(f"seed={seed}\n{short}", fontsize=8)
    plt.suptitle("Stable Diffusion v1.5 — 6 prompts × 2 seeds (50 steps, guidance 7.5)", fontsize=11)
    plt.tight_layout()
    grid_path = out_dir / "text_to_face_grid_4x3.png"
    plt.savefig(grid_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved grid: {grid_path}")


def run_guidance_sweep(
    out_dir: Path, device: torch.device, dtype: torch.dtype, pipe=None
) -> None:
    """One row: seven guidance values, 50 steps, fixed seed."""
    out_dir = out_dir.resolve()
    _ensure_dir(out_dir / "sweeps")

    prompt = TEXT_PROMPTS[SWEEP_PROMPT_INDEX]
    own_pipe = pipe is None
    if own_pipe:
        pipe = load_text_pipe(device, dtype)

    fig, axes = plt.subplots(1, len(GUIDANCE_SCALES), figsize=(21, 4))
    ax_list = np.atleast_1d(axes).ravel()
    for i, g in enumerate(GUIDANCE_SCALES):
        gen = torch.Generator(device=device).manual_seed(SWEEP_SEED)
        im = pipe(
            prompt,
            num_inference_steps=50,
            guidance_scale=float(g),
            generator=gen,
        ).images[0]
        im.save(out_dir / "sweeps" / f"guidance_{g}.png")
        ax_list[i].imshow(np.asarray(im))
        ax_list[i].axis("off")
        ax_list[i].set_title(f"guidance={g}", fontsize=10)
    fig.suptitle(f"Guidance scale sweep (50 steps, seed={SWEEP_SEED})\n{prompt}", fontsize=9)
    plt.tight_layout()
    path = out_dir / "sweep_guidance_row.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")
    if own_pipe:
        del pipe
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_steps_sweep(
    out_dir: Path, device: torch.device, dtype: torch.dtype, pipe=None
) -> None:
    """One row: seven step counts, guidance 7.5, fixed seed."""
    out_dir = out_dir.resolve()
    _ensure_dir(out_dir / "sweeps")

    prompt = TEXT_PROMPTS[SWEEP_PROMPT_INDEX]
    own_pipe = pipe is None
    if own_pipe:
        pipe = load_text_pipe(device, dtype)

    fig, axes = plt.subplots(1, len(INFERENCE_STEPS_LIST), figsize=(21, 4))
    ax_list = np.atleast_1d(axes).ravel()
    for i, steps in enumerate(INFERENCE_STEPS_LIST):
        gen = torch.Generator(device=device).manual_seed(SWEEP_SEED)
        im = pipe(
            prompt,
            num_inference_steps=int(steps),
            guidance_scale=7.5,
            generator=gen,
        ).images[0]
        im.save(out_dir / "sweeps" / f"steps_{steps}.png")
        ax_list[i].imshow(np.asarray(im))
        ax_list[i].axis("off")
        ax_list[i].set_title(f"steps={steps}", fontsize=10)
    fig.suptitle(f"Inference steps sweep (guidance=7.5, seed={SWEEP_SEED})\n{prompt}", fontsize=9)
    plt.tight_layout()
    path = out_dir / "sweep_steps_row.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")
    if own_pipe:
        del pipe
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_both_sweeps(out_dir: Path, device: torch.device, dtype: torch.dtype) -> None:
    """Load pipeline once; run guidance then steps sweeps."""
    pipe = load_text_pipe(device, dtype)
    run_guidance_sweep(out_dir, device, dtype, pipe=pipe)
    run_steps_sweep(out_dir, device, dtype, pipe=pipe)
    del pipe
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stable Diffusion text-to-face and sweeps")
    p.add_argument(
        "command",
        choices=("all", "text", "sweeps"),
        help="all: text + sweeps; text / sweeps: partial",
    )
    p.add_argument("--out_dir", type=str, default="./outputs/sd")
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv if argv is not None else sys.argv[1:])
    out_dir = Path(args.out_dir)
    _ensure_dir(out_dir)
    device, dtype = get_device_dtype()

    if args.command in ("all", "text"):
        run_text_to_face(out_dir, device, dtype)
    if args.command in ("all", "sweeps"):
        run_both_sweeps(out_dir, device, dtype)

    print("Done.")


if __name__ == "__main__":
    main()
