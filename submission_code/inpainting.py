#!/usr/bin/env python3
"""
Stable Diffusion inpainting on CelebA (or any face) images — four mask experiments.

Uses ``runwayml/stable-diffusion-inpainting`` via HuggingFace ``diffusers``.

Example::

    python inpainting.py --celeba_root ./celeba64 --out_dir ./outputs/inpaint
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
from PIL import Image, ImageDraw

SD_INPAINT_ID = "runwayml/stable-diffusion-inpainting"


def get_device_dtype() -> Tuple[torch.device, torch.dtype]:
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.float16
    print("Warning: CUDA not available — inpainting on CPU is very slow.", file=sys.stderr)
    return torch.device("cpu"), torch.float32


def load_inpaint_pipe(device: torch.device, dtype: torch.dtype):
    from diffusers import StableDiffusionInpaintPipeline

    pipe = StableDiffusionInpaintPipeline.from_pretrained(SD_INPAINT_ID, torch_dtype=dtype)
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=False)
    if hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing()
    return pipe


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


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
    """Upper forehead / hairline band for creative experiment."""
    m = Image.new("L", (512, 512), 0)
    d = ImageDraw.Draw(m)
    d.rectangle([80, 0, 432, 140], fill=255)
    return m


def _overlay_mask_rgb(
    base: Image.Image, mask_l: Image.Image, color: Tuple[int, int, int] = (255, 80, 80)
) -> Image.Image:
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
        raise FileNotFoundError(f"Need at least {n} images under {root}; found {len(paths)}")
    idxs = [0, len(paths) // 4, len(paths) // 2, (3 * len(paths)) // 4]
    return [paths[i] for i in idxs[:n]]


def run_inpainting(out_dir: Path, celeba_root: str, device: torch.device, dtype: torch.dtype) -> None:
    """Four experiments: hair, accessories, expression, creative crown."""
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

        cols = 2 + len(prompt_list)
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
    p = argparse.ArgumentParser(description="SD inpainting experiments")
    p.add_argument("--out_dir", type=str, default="./outputs/inpaint")
    p.add_argument(
        "--celeba_root",
        type=str,
        required=True,
        help="Folder with face images (recursive) for source photos",
    )
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv if argv is not None else sys.argv[1:])
    if not os.path.isdir(args.celeba_root):
        raise SystemExit(f"Missing folder: {args.celeba_root}")
    out_dir = Path(args.out_dir)
    _ensure_dir(out_dir)
    device, dtype = get_device_dtype()
    run_inpainting(out_dir, args.celeba_root, device, dtype)
    print("Done.")


if __name__ == "__main__":
    main()
