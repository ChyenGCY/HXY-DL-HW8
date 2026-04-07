#!/usr/bin/env python3
"""
Homework 8 — Task 3: CelebA-64 DCGAN training, pretrained diffusion sampling, and FID.

Architecture and training loop follow DCGAN conventions; the Generator/Discriminator
topology is inspired by DLStudio's DG1 (AdversarialLearning), cited in comments.

Typical usage (paths are examples — adjust to your machine):

  # Train DCGAN (expects CelebA images under a folder; see --celeba_root help)
  python hw8.py train --celeba_root ./celeba64/images --epochs 50 --out_dir ./outputs/task3

  # Sample 1024 faces from a pretrained diffusion checkpoint (DLStudio UNet)
  python hw8.py diffusion --checkpoint ./diffusion_weights/ema_0.9999_XXXXXX.pt \\
      --out_dir ./outputs/task3/diffusion

  # Generate 1024 GAN images from a saved Generator for FID
  python hw8.py save_gan_images --generator_ckpt ./outputs/task3/generator.pt \\
      --out_dir ./outputs/task3/gan_images --num_images 1024

  # FID: real CelebA folder vs GAN images vs diffusion images
  python hw8.py fid --real_dir ./celeba64/images --gan_dir ./outputs/task3/gan_images \\
      --diffusion_dir ./outputs/task3/diffusion/png
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from pathlib import Path
from typing import List, Sequence, Tuple

import matplotlib

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.utils as vutils
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# ---------------------------------------------------------------------------
# Optional: pytorch-fid (Task 3.3.3)
# ---------------------------------------------------------------------------
try:
    from pytorch_fid.fid_score import (
        calculate_activation_statistics,
        calculate_frechet_distance,
    )
    from pytorch_fid.inception import InceptionV3
except ImportError:
    InceptionV3 = None  # type: ignore

# ---------------------------------------------------------------------------
# Optional: DLStudio diffusion (Task 3.3.2) — same UNet as GenerateNewImageSamples.py
# ---------------------------------------------------------------------------
try:
    from GenerativeDiffusion import GaussianDiffusion, UNetModel
except ImportError:
    GaussianDiffusion = UNetModel = None  # type: ignore


# Image extensions compatible with loading and FID
_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPG", ".JPEG", ".PNG")


def list_image_files(root: str, recursive: bool = True) -> List[str]:
    """Collect image paths under root for datasets and FID."""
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


class CelebAImageDataset(Dataset):
    """
    Loads all images from a directory tree (flat or nested). Images are resized
    to 64×64 and normalized to [-1, 1].
    """

    def __init__(self, root: str, image_size: int = 64) -> None:
        self.paths = list_image_files(root, recursive=True)
        self.transform = transforms.Compose(
            [
                transforms.Resize(image_size),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ]
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        path = self.paths[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img)


def weights_init(m: nn.Module) -> None:
    """
    DCGAN-style initialization from DLStudio AdversarialLearning.weights_init
    (normal for Conv / ConvTranspose; BatchNorm weight ~ N(1, 0.02), bias 0).
    """

    classname = m.__class__.__name__
    if "Conv" in classname:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif "BatchNorm" in classname:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


class CelebA64Generator(nn.Module):
    """
    Maps a 100×1×1 noise tensor to 3×64×64 RGB in [-1, 1] via ConvTranspose2d
    stack (DCGAN 4-2-1), with BatchNorm on all but the last conv (no BN before Tanh).

    Spatial trace (H = W, square; formula
    H_out = (H_in - 1) * stride + kernel - 2 * padding):

    - Input z reshaped to (B, 100, 1, 1).
    - conv1: k=4, s=1, p=0  → (1-1)*1 + 4 - 0 = 4  → 4×4, 512 channels.
    - conv2: k=4, s=2, p=1  → (4-1)*2 + 4 - 2 = 8  → 8×8, 256 ch.
    - conv3: k=4, s=2, p=1  → 16×16, 128 ch.
    - conv4: k=4, s=2, p=1  → 32×32, 64 ch.
    - conv5: k=4, s=2, p=1  → 64×64, 3 ch → Tanh.
    """

    def __init__(self, nz: int = 100) -> None:
        super().__init__()
        self.nz = nz
        self.latent_to_image = nn.ConvTranspose2d(
            nz, 512, kernel_size=4, stride=1, padding=0, bias=False
        )
        self.up1 = nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1, bias=False)
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1, bias=False)
        self.up3 = nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1, bias=False)
        self.up4 = nn.ConvTranspose2d(64, 3, kernel_size=4, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(512)
        self.bn2 = nn.BatchNorm2d(256)
        self.bn3 = nn.BatchNorm2d(128)
        self.bn4 = nn.BatchNorm2d(64)
        self.tanh = nn.Tanh()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.latent_to_image(x)
        x = torch.relu(self.bn1(x))
        x = self.up1(x)
        x = torch.relu(self.bn2(x))
        x = self.up2(x)
        x = torch.relu(self.bn3(x))
        x = self.up3(x)
        x = torch.relu(self.bn4(x))
        x = self.up4(x)
        return self.tanh(x)


class CelebA64Discriminator(nn.Module):
    """
    Strided convolutions 64→32→16→8→4→1; BatchNorm after the first conv only
    (no BN on the first layer, per DCGAN). LeakyReLU; final scalar logit per image.
    """

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=4, stride=2, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1)
        self.conv4 = nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1)
        self.conv5 = nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=0)
        self.bn2 = nn.BatchNorm2d(128)
        self.bn3 = nn.BatchNorm2d(256)
        self.bn4 = nn.BatchNorm2d(512)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = nn.functional.leaky_relu(self.conv1(x), 0.2, inplace=True)
        x = self.bn2(self.conv2(x))
        x = nn.functional.leaky_relu(x, 0.2, inplace=True)
        x = self.bn3(self.conv3(x))
        x = nn.functional.leaky_relu(x, 0.2, inplace=True)
        x = self.bn4(self.conv4(x))
        x = nn.functional.leaky_relu(x, 0.2, inplace=True)
        x = self.conv5(x)
        return x


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def write_generator_spatial_trace(path: str) -> None:
    """Write ConvTranspose2d spatial dimension trace for the report."""
    lines = [
        "CelebA64Generator spatial trace (H_out = (H_in - 1) * s + k - 2p)",
        "",
        "Layer  latent_to_image:  H_in=1, k=4, s=1, p=0  → H_out = 0 + 4 = 4",
        "Layer  up1:              H_in=4, k=4, s=2, p=1  → H_out = 6 + 4 - 2 = 8",
        "Layer  up2:              H_in=8  → 16",
        "Layer  up3:              H_in=16 → 32",
        "Layer  up4:              H_in=32 → 64  (output 3×64×64, Tanh)",
    ]
    text = "\n".join(lines) + "\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


def tensor_to_image_grid(
    tensor: torch.Tensor,
    nrow: int,
    path: str,
    value_range: Tuple[float, float] = (-1.0, 1.0),
) -> None:
    """Save a batch of images (B,3,H,W) in [-1,1] as a grid PNG."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    vutils.save_image(tensor, path, nrow=nrow, normalize=True, value_range=value_range)


def train_dcgan(
    celeba_root: str,
    out_dir: str,
    epochs: int = 50,
    batch_size: int = 32,
    lr: float = 2e-4,
    beta1: float = 0.5,
    nz: int = 100,
    num_workers: int = 2,
    snapshot_epochs: Sequence[int] = (1, 10, 25, 50),
) -> None:
    """Train DCGAN on CelebA-64; save losses, grids, snapshots, and Generator weights."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    dataset = CelebAImageDataset(celeba_root, image_size=64)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
    )

    netG = CelebA64Generator(nz=nz).to(device)
    netD = CelebA64Discriminator().to(device)
    netG.apply(weights_init)
    netD.apply(weights_init)

    print(f"Generator parameters:   {count_parameters(netG):,}")
    print(f"Discriminator parameters: {count_parameters(netD):,}")
    write_generator_spatial_trace(os.path.join(out_dir, "generator_spatial_trace.txt"))

    # TTUR-style balancing: slightly slower D helps avoid D overpowering G.
    optimD = optim.Adam(netD.parameters(), lr=lr * 0.5, betas=(beta1, 0.999))
    optimG = optim.Adam(netG.parameters(), lr=lr, betas=(beta1, 0.999))
    criterion = nn.BCEWithLogitsLoss()

    fixed_noise = torch.randn(16, nz, 1, 1, device=device)
    snapshot_epochs_set = set(snapshot_epochs)
    snapshot_buffers: dict[int, torch.Tensor] = {}

    G_losses: List[float] = []
    D_losses: List[float] = []
    # One-sided label smoothing for real labels also reduces D overconfidence.
    real_label = 0.9
    fake_label = 0.0

    print(f"Training on {device} | batches/epoch: {len(dataloader)}")
    start = time.perf_counter()

    for epoch in range(epochs):
        for i, real_cpu in enumerate(dataloader):
            real_images = real_cpu.to(device)
            b_size = real_images.size(0)

            # ----- Discriminator -----
            netD.zero_grad()
            label = torch.full((b_size,), real_label, dtype=torch.float, device=device)
            output = netD(real_images).view(-1)
            loss_d_real = criterion(output, label)
            loss_d_real.backward()

            noise = torch.randn(b_size, nz, 1, 1, device=device)
            fakes = netG(noise)
            label.fill_(fake_label)
            output = netD(fakes.detach()).view(-1)
            loss_d_fake = criterion(output, label)
            loss_d_fake.backward()
            loss_d = loss_d_real + loss_d_fake
            optimD.step()

            # ----- Generator -----
            netG.zero_grad()
            label.fill_(real_label)
            output = netD(fakes).view(-1)
            loss_g = criterion(output, label)
            loss_g.backward()
            optimG.step()

            G_losses.append(loss_g.item())
            D_losses.append(loss_d.item())

        # Snapshots at end of selected epochs (1-based epoch index)
        ep = epoch + 1
        if ep in snapshot_epochs_set:
            with torch.no_grad():
                snap = netG(fixed_noise).detach().cpu()
            snapshot_buffers[ep] = snap
            tensor_to_image_grid(snap, nrow=4, path=os.path.join(out_dir, f"snapshot_epoch_{ep:03d}.png"))

        if (epoch + 1) % max(1, epochs // 10) == 0 or epoch == 0:
            elapsed = time.perf_counter() - start
            print(
                f"[epoch {epoch + 1}/{epochs}] "
                f"last_D={D_losses[-1]:.4f} last_G={G_losses[-1]:.4f} "
                f"elapsed={elapsed:.0f}s"
            )

    # Loss plot (iterations)
    plt.figure(figsize=(10, 5))
    plt.plot(D_losses, label="Discriminator")
    plt.plot(G_losses, label="Generator")
    plt.xlabel("Training iteration")
    plt.ylabel("BCE loss")
    plt.title("Discriminator and Generator loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "gan_losses.png"), dpi=150)
    plt.close()

    # Final 4×4 grid
    with torch.no_grad():
        final_grid = netG(fixed_noise).detach().cpu()
    tensor_to_image_grid(final_grid, nrow=4, path=os.path.join(out_dir, "gan_final_4x4.png"))

    # Combined snapshot figure: one 4×4 grid per epoch, stacked vertically
    ordered_eps = sorted(snapshot_buffers.keys())
    if ordered_eps:
        row_grids = [
            vutils.make_grid(snapshot_buffers[ep], nrow=4, padding=2, normalize=True, value_range=(-1.0, 1.0))
            for ep in ordered_eps
        ]
        big = torch.cat(row_grids, dim=1)
        parent = os.path.dirname(os.path.abspath(os.path.join(out_dir, "gan_snapshots_stacked.png")))
        os.makedirs(parent, exist_ok=True)
        vutils.save_image(big, os.path.join(out_dir, "gan_snapshots_stacked.png"))

    ckpt_path = os.path.join(out_dir, "generator.pt")
    torch.save(netG.state_dict(), ckpt_path)
    meta_path = os.path.join(out_dir, "training_meta.txt")
    with open(meta_path, "w", encoding="utf-8") as f:
        f.write(f"epochs={epochs}\nbatch_size={batch_size}\nlr={lr}\n")
        f.write(f"generator_params={count_parameters(netG)}\n")
        f.write(f"discriminator_params={count_parameters(netD)}\n")
    print(f"Saved generator to {ckpt_path}")


@torch.no_grad()
def save_gan_images(
    generator_ckpt: str,
    out_dir: str,
    num_images: int = 1024,
    batch_size: int = 64,
    nz: int = 100,
) -> None:
    """Generate PNGs from a trained Generator for FID (flat directory)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    netG = CelebA64Generator(nz=nz).to(device)
    netG.load_state_dict(torch.load(generator_ckpt, map_location=device))
    netG.eval()
    os.makedirs(out_dir, exist_ok=True)

    n_done = 0
    while n_done < num_images:
        bs = min(batch_size, num_images - n_done)
        z = torch.randn(bs, nz, 1, 1, device=device)
        imgs = netG(z).cpu()
        for j in range(bs):
            path = os.path.join(out_dir, f"gan_{n_done + j:05d}.png")
            vutils.save_image(imgs[j], path, normalize=True, value_range=(-1.0, 1.0))
        n_done += bs
    print(f"Wrote {num_images} images to {out_dir}")


def run_diffusion_sampling(
    checkpoint: str,
    out_dir: str,
    num_samples: int = 1024,
    batch_size: int = 8,
) -> None:
    """
    Load pretrained CelebA-64 diffusion UNet and write samples + PNGs.
    Mirrors DLStudio ExamplesDiffusion/GenerateNewImageSamples.py settings.
    """
    if GaussianDiffusion is None or UNetModel is None:
        raise ImportError("GenerativeDiffusion (DLStudio) is not installed.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    gauss_diffusion = GaussianDiffusion(num_diffusion_timesteps=1000)
    network = UNetModel(
        in_channels=3,
        model_channels=128,
        out_channels=3,
        num_res_blocks=2,
        attention_resolutions=(4, 8),
        channel_mult=(1, 2, 3, 4),
        num_heads=1,
        attention=True,
    )
    network.load_state_dict(torch.load(checkpoint, map_location=device))
    network.to(device)
    network.eval()

    image_size = 64
    all_images: List[np.ndarray] = []
    n_gen = 0
    while n_gen < num_samples:
        bs = min(batch_size, num_samples - n_gen)
        sample = gauss_diffusion.p_sampler_for_image_generation(
            network,
            (bs, 3, image_size, image_size),
            device=device,
            clip_denoised=True,
        )
        sample = ((sample + 1) * 127.5).clamp(0, 255).to(torch.uint8)
        sample = sample.permute(0, 2, 3, 1).contiguous()
        all_images.append(sample.cpu().numpy())
        n_gen += bs

    arr = np.concatenate(all_images, axis=0)[:num_samples]
    shape_str = "x".join(str(x) for x in arr.shape)
    npz_path = os.path.join(out_dir, f"samples_{shape_str}.npz")
    np.savez(npz_path, arr)

    png_dir = os.path.join(out_dir, "png")
    os.makedirs(png_dir, exist_ok=True)
    for i in range(arr.shape[0]):
        Image.fromarray(arr[i]).save(os.path.join(png_dir, f"diff_{i:05d}.png"))
    print(f"Saved NPZ: {npz_path}")
    print(f"Saved {arr.shape[0]} PNGs under {png_dir}")


def compute_fid_for_task3(
    real_dir: str,
    gan_dir: str,
    diffusion_png_dir: str,
    batch_size: int = 50,
    dims: int = 2048,
) -> Tuple[float, float]:
    """
    FID(real, GAN) and FID(real, diffusion) using pytorch-fid Inception features.
    """
    if InceptionV3 is None:
        raise ImportError("pytorch-fid is required. pip install pytorch-fid")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    block_idx = InceptionV3.BLOCK_INDEX_BY_DIM[dims]
    model = InceptionV3([block_idx]).to(device)

    real_files = list_image_files(real_dir, recursive=True)
    gan_files = sorted(glob.glob(os.path.join(gan_dir, "gan_*.png")))
    diff_files = sorted(glob.glob(os.path.join(diffusion_png_dir, "diff_*.png")))
    if len(gan_files) < 2 or len(diff_files) < 2:
        raise FileNotFoundError("Need gan_*.png and diff_*.png files in the given folders.")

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


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="HW8 Task 3 — CelebA GAN, diffusion, FID")
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="Train DCGAN on CelebA-64")
    t.add_argument("--celeba_root", type=str, required=True, help="Folder containing CelebA JPG/PNG (any subfolders)")
    t.add_argument("--out_dir", type=str, default="./outputs/task3_gan")
    t.add_argument("--epochs", type=int, default=50)
    t.add_argument("--batch_size", type=int, default=32)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--num_workers", type=int, default=2)

    d = sub.add_parser("diffusion", help="Sample from pretrained diffusion checkpoint")
    d.add_argument("--checkpoint", type=str, required=True)
    d.add_argument("--out_dir", type=str, default="./outputs/task3_diffusion")
    d.add_argument("--num_samples", type=int, default=1024)
    d.add_argument("--batch_size", type=int, default=8)

    g = sub.add_parser("save_gan_images", help="Export 1024 GAN PNGs for FID")
    g.add_argument("--generator_ckpt", type=str, required=True)
    g.add_argument("--out_dir", type=str, required=True)
    g.add_argument("--num_images", type=int, default=1024)

    f = sub.add_parser("fid", help="Compute FID vs real images")
    f.add_argument("--real_dir", type=str, required=True)
    f.add_argument("--gan_dir", type=str, required=True)
    f.add_argument("--diffusion_dir", type=str, required=True, help="Folder with diff_*.png")

    return p


def main(argv: Sequence[str] | None = None) -> None:
    # Non-interactive backend for CLI (notebooks should set %matplotlib inline before import)
    matplotlib.use("Agg")
    argv = argv if argv is not None else sys.argv[1:]
    args = _build_arg_parser().parse_args(argv)

    if args.command == "train":
        train_dcgan(
            args.celeba_root,
            args.out_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            num_workers=args.num_workers,
        )
    elif args.command == "diffusion":
        run_diffusion_sampling(
            args.checkpoint,
            args.out_dir,
            num_samples=args.num_samples,
            batch_size=args.batch_size,
        )
    elif args.command == "save_gan_images":
        save_gan_images(args.generator_ckpt, args.out_dir, num_images=args.num_images)
    elif args.command == "fid":
        fid_gan, fid_df = compute_fid_for_task3(args.real_dir, args.gan_dir, args.diffusion_dir)
        print(f"FID (real vs GAN):       {fid_gan:.4f}")
        print(f"FID (real vs diffusion): {fid_df:.4f}")


if __name__ == "__main__":
    main()
