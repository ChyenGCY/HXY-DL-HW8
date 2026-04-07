#!/usr/bin/env python3
"""
Fréchet Inception Distance (FID) between real images and generated folders.

Uses ``pytorch-fid`` (Seitzer) InceptionV3 activations, as in the homework spec.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from typing import List, Sequence, Tuple

import torch

try:
    from pytorch_fid.fid_score import (
        calculate_activation_statistics,
        calculate_frechet_distance,
    )
    from pytorch_fid.inception import InceptionV3
except ImportError as exc:
    InceptionV3 = None  # type: ignore
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None

_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPG", ".JPEG", ".PNG")


def list_image_files(root: str, recursive: bool = True) -> List[str]:
    """Collect sorted image paths under ``root``."""
    root = os.path.abspath(root)
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Not a directory: {root}")
    out: List[str] = []
    if recursive:
        for ext in _IMAGE_EXTS:
            out.extend(glob.glob(os.path.join(root, "**", f"*{ext}"), recursive=True))
    else:
        for ext in _IMAGE_EXTS:
            out.extend(glob.glob(os.path.join(root, f"*{ext}")))
    out = sorted(set(out))
    if not out:
        raise FileNotFoundError(f"No images found under {root}")
    return out


def compute_fid_gan_and_diffusion(
    real_dir: str,
    gan_dir: str,
    diffusion_png_dir: str,
    batch_size: int = 50,
    dims: int = 2048,
) -> Tuple[float, float]:
    """
    FID(real, GAN) and FID(real, diffusion) for homework Task 3.3.3.

    Expects ``gan_dir/gan_*.png`` and ``diffusion_png_dir/diff_*.png``.
    """
    if InceptionV3 is None:
        raise ImportError("pytorch-fid is required: pip install pytorch-fid") from _IMPORT_ERROR

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    block_idx = InceptionV3.BLOCK_INDEX_BY_DIM[dims]
    model = InceptionV3([block_idx]).to(device)

    real_files = list_image_files(real_dir, recursive=True)
    gan_files = sorted(glob.glob(os.path.join(gan_dir, "gan_*.png")))
    diff_files = sorted(glob.glob(os.path.join(diffusion_png_dir, "diff_*.png")))
    if len(gan_files) < 2 or len(diff_files) < 2:
        raise FileNotFoundError("Need gan_*.png and diff_*.png in the given folders.")

    m_real, s_real = calculate_activation_statistics(
        real_files, model, batch_size=batch_size, dims=dims, device=device
    )
    m_gan, s_gan = calculate_activation_statistics(
        gan_files, model, batch_size=batch_size, dims=dims, device=device
    )
    m_df, s_df = calculate_activation_statistics(
        diff_files, model, batch_size=batch_size, dims=dims, device=device
    )
    fid_gan = calculate_frechet_distance(m_real, s_real, m_gan, s_gan)
    fid_diff = calculate_frechet_distance(m_real, s_real, m_df, s_df)
    return float(fid_gan), float(fid_diff)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="FID vs real CelebA images")
    p.add_argument("--real_dir", type=str, required=True)
    p.add_argument("--gan_dir", type=str, required=True)
    p.add_argument("--diffusion_dir", type=str, required=True, help="Folder with diff_*.png")
    p.add_argument("--batch_size", type=int, default=50)
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_parser().parse_args(argv if argv is not None else sys.argv[1:])
    fid_gan, fid_diff = compute_fid_gan_and_diffusion(
        args.real_dir,
        args.gan_dir,
        args.diffusion_dir,
        batch_size=args.batch_size,
    )
    print(f"FID (real vs GAN):       {fid_gan:.4f}")
    print(f"FID (real vs diffusion): {fid_diff:.4f}")


if __name__ == "__main__":
    main()
