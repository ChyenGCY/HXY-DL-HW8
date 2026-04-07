#!/usr/bin/env python3
"""
Homework 8 — Task 4: Stable Diffusion text-to-face, guidance/steps sweeps, inpainting.

Uses HuggingFace diffusers (runwayml/stable-diffusion-v1-5 and stable-diffusion-inpainting).

GPU strongly recommended. First run downloads ~5 GB per model from HuggingFace.

Example:
  python hw8_task4.py all --celeba_root ./celeba64 --out_dir ./outputs/task4
  python hw8_task4.py text --out_dir ./outputs/task4
  python hw8_task4.py sweeps --out_dir ./outputs/task4
  python hw8_task4.py inpaint --celeba_root ./celeba64 --out_dir ./outputs/task4
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path
from typing import List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Task 4.2 — six prompts × two seeds
# ---------------------------------------------------------------------------
TEXT_PROMPTS: List[str] = [
    "portrait photo of a smiling young woman with brown hair",
    "portrait photo of an old man with a beard and glasses",
    "portrait photo of a woman with blonde hair and sunglasses",
    "portrait photo of a young man, serious expression, black hair",
    "watercolor painting of a woman's face, artistic style",
    "pencil sketch portrait of an elderly person",
]

SEEDS: Tuple[int, int] = (42, 123)

# Task 4.3 — sweeps (one prompt from list, fixed seed for comparability)
SWEEP_PROMPT_INDEX = 0
SWEEP_SEED = 42
GUIDANCE_SCALES: Tuple[float, ...] = (1.0, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0)
INFERENCE_STEPS_LIST: Tuple[int, ...] = (5, 10, 20, 30, 50, 75, 100)

SD_MODEL_ID = "runwayml/stable-diffusion-v1-5"
INPAINT_MODEL_ID = "runwayml/stable-diffusion-inpainting"


def get_device_dtype() -> Tuple[torch.device, torch.dtype]:
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.float16
    print("Warning: CUDA not available — Stable Diffusion on CPU is very slow.", file=sys.stderr)
    return torch.device("cpu"), torch.float32


def load_text_pipe(device: torch.device, dtype: torch.dtype):
    from diffusers import StableDiffusionPipeline

    pipe = StableDiffusionPipeline.from_pretrained(SD_MODEL_ID, torch_dtype=dtype)
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=False)
    if hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing()
    return pipe


def load_inpaint_pipe(device: torch.device, dtype: torch.dtype):
    from diffusers import StableDiffusionInpaintPipeline

    pipe = StableDiffusionInpaintPipeline.from_pretrained(INPAINT_MODEL_ID, torch_dtype=dtype)
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=False)
    if hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing()
    return pipe


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def run_text_to_face(out_dir: Path, device: torch.device, dtype: torch.dtype) -> None:
    """Task 4.2: 6 prompts × 2 seeds = 12 images; 4×3 grid with labels."""
    out_dir = out_dir.resolve()
    img_dir = out_dir / "text_to_face"
    _ensure_dir(img_dir)

    pipe = load_text_pipe(device, dtype)
    images_for_grid: List[Tuple[Image.Image, str, int]] = []

    for pi, prompt in enumerate(TEXT_PROMPTS):
        for sj, seed in enumerate(SEEDS):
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

    # 4 rows × 3 columns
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
    """Task 4.3A: one row, 7 guidance values, steps=50, same seed."""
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
    """Task 4.3B: one row, 7 step counts, guidance=7.5, same seed."""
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
    """Load text-to-image pipeline once; run guidance then steps sweeps."""
    pipe = load_text_pipe(device, dtype)
    run_guidance_sweep(out_dir, device, dtype, pipe=pipe)
    run_steps_sweep(out_dir, device, dtype, pipe=pipe)
    del pipe
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _resize_512(im: Image.Image) -> Image.Image:
    return im.resize((512, 512), Image.Resampling.LANCZOS)


def _mask_hair() -> Image.Image:
    """White = inpaint region (top band — hair)."""
    m = Image.new("L", (512, 512), 0)
    d = ImageDraw.Draw(m)
    d.rectangle([0, 0, 512, 185], fill=255)
    return m


def _mask_eyes() -> Image.Image:
    """Ellipse over eye region."""
    m = Image.new("L", (512, 512), 0)
    d = ImageDraw.Draw(m)
    d.ellipse([110, 155, 402, 265], fill=255)
    return m


def _mask_mouth() -> Image.Image:
    """Lower face — mouth and chin."""
    m = Image.new("L", (512, 512), 0)
    d = ImageDraw.Draw(m)
    d.rectangle([95, 300, 417, 505], fill=255)
    return m


def _mask_forehead_creative() -> Image.Image:
    """Upper forehead / hairline band for creative experiment (e.g. crown)."""
    m = Image.new("L", (512, 512), 0)
    d = ImageDraw.Draw(m)
    d.rectangle([80, 0, 432, 140], fill=255)
    return m


def _overlay_mask_rgb(base: Image.Image, mask_l: Image.Image, color: Tuple[int, int, int] = (255, 80, 80)) -> Image.Image:
    """RGB overlay for visualization (mask white regions tinted)."""
    base = base.convert("RGB")
    arr = np.array(base, dtype=np.float32)
    mk = np.array(mask_l, dtype=np.float32) / 255.0
    mk = mk[..., np.newaxis]
    tint = np.array(color, dtype=np.float32)
    blended = arr * (1 - 0.45 * mk) + tint * (0.45 * mk)
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))


def _pick_celeba_paths(root: str, n: int = 4) -> List[str]:
    paths: List[str] = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG"):
        paths.extend(glob.glob(os.path.join(root, "**", ext), recursive=True))
    paths = sorted(set(paths))
    if len(paths) < n:
        raise FileNotFoundError(
            f"Need at least {n} images under {root}; found {len(paths)}"
        )
    # Spread indices across dataset
    idxs = [0, len(paths) // 4, len(paths) // 2, (3 * len(paths)) // 4]
    return [paths[i] for i in idxs[:n]]


def run_inpainting(out_dir: Path, celeba_root: str, device: torch.device, dtype: torch.dtype) -> None:
    """Task 4.4: four experiments, each saved as a row figure."""
    out_dir = out_dir.resolve()
    inp_dir = out_dir / "inpainting"
    _ensure_dir(inp_dir)

    paths = _pick_celeba_paths(celeba_root, 4)
    pipe = load_inpaint_pipe(device, dtype)

    experiments: List[Tuple[str, Image.Image, List[Tuple[str, str]]]] = [
        (
            "1_hair_color",
            _mask_hair(),
            [
                ("blonde hair, portrait photo", "hair_blonde"),
                ("bright blue hair, portrait photo", "hair_blue"),
            ],
        ),
        (
            "2_accessories",
            _mask_eyes(),
            [
                ("wearing large stylish sunglasses, portrait", "eyes_sunglasses"),
                ("natural eyes without glasses, portrait photo", "eyes_natural"),
            ],
        ),
        (
            "3_expression",
            _mask_mouth(),
            [
                ("wide smile showing teeth, portrait photo", "mouth_smile"),
                ("serious expression, closed mouth, portrait", "mouth_serious"),
            ],
        ),
        (
            "4_creative_crown",
            _mask_forehead_creative(),
            [
                ("golden ornate crown on head, royal portrait photo", "crown_gold"),
            ],
        ),
    ]

    for exp_idx, (exp_name, mask_l, prompt_list) in enumerate(experiments):
        src_path = paths[exp_idx]
        base = _resize_512(Image.open(src_path).convert("RGB"))
        overlay = _overlay_mask_rgb(base, mask_l)

        cols = 2 + len(prompt_list)  # original + overlay + variants
        fig, axes = plt.subplots(1, cols, figsize=(4 * cols, 4.5))
        if cols == 3:
            axes = [axes[0], axes[1], axes[2]]
        for ax in axes:
            ax.axis("off")

        axes[0].imshow(base)
        axes[0].set_title("Original", fontsize=9)
        axes[1].imshow(overlay)
        axes[1].set_title("Mask overlay", fontsize=9)

        gen = torch.Generator(device=device).manual_seed(42 + exp_idx)
        for j, (prompt, tag) in enumerate(prompt_list):
            result = pipe(
                prompt=prompt,
                image=base,
                mask_image=mask_l.convert("RGB"),
                num_inference_steps=50,
                guidance_scale=7.5,
                generator=gen,
            ).images[0]
            out_name = f"{exp_name}_{tag}.png"
            result.save(inp_dir / out_name)
            axes[2 + j].imshow(np.asarray(result))
            axes[2 + j].set_title(prompt[:40] + ("…" if len(prompt) > 40 else ""), fontsize=7)

        fig.suptitle(f"Inpainting — {exp_name}", fontsize=10)
        plt.tight_layout()
        fig_path = out_dir / f"inpaint_row_{exp_name}.png"
        plt.savefig(fig_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved: {fig_path}")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="HW8 Task 4 — Stable Diffusion")
    p.add_argument(
        "command",
        choices=("all", "text", "sweeps", "inpaint"),
        help="all: full pipeline; text/sweeps/inpaint: partial",
    )
    p.add_argument("--out_dir", type=str, default="./outputs/task4_sd")
    p.add_argument(
        "--celeba_root",
        type=str,
        default="./celeba64",
        help="Folder with CelebA images (recursive) for inpainting",
    )
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv if argv is not None else sys.argv[1:])
    out_dir = Path(args.out_dir)
    _ensure_dir(out_dir)
    device, dtype = get_device_dtype()

    if args.command in ("all", "text"):
        run_text_to_face(out_dir, device, dtype)
    if args.command in ("all", "sweeps"):
        run_guidance_sweep(out_dir, device, dtype)
        run_steps_sweep(out_dir, device, dtype)
    if args.command in ("all", "inpaint"):
        if not os.path.isdir(args.celeba_root):
            raise SystemExit(f"Missing CelebA folder: {args.celeba_root}")
        run_inpainting(out_dir, args.celeba_root, device, dtype)

    print("Done.")


if __name__ == "__main__":
    main()
