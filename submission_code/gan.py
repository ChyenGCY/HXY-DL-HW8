#!/usr/bin/env python3
"""
CelebA-64 DCGAN: Generator, Discriminator, training, and image export.

Architecture follows DCGAN conventions (Radford et al.) and is inspired by
DLStudio's DG1 (``AdversarialLearning`` / ``dcgan_DG1.py``); cite DLStudio
when reusing patterns (``weights_init``, 4-2-1 conv stack).
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from typing import List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.utils as vutils
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPG", ".JPEG", ".PNG")


def list_image_files(root: str, recursive: bool = True) -> List[str]:
    """Return sorted image paths under ``root``."""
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
    """Resize to 64×64, normalize to ``[-1, 1]`` (matches ``Tanh`` output)."""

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
    """DCGAN init (DLStudio ``AdversarialLearning.weights_init`` style)."""
    classname = m.__class__.__name__
    if "Conv" in classname:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif "BatchNorm" in classname:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


class CelebA64Generator(nn.Module):
    """100×1×1 noise → 3×64×64 RGB in ``[-1, 1]`` via ``ConvTranspose2d`` stack."""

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
    """Strided convolutions → single logit per image (``BCEWithLogitsLoss``)."""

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


def tensor_to_image_grid(
    tensor: torch.Tensor,
    nrow: int,
    path: str,
    value_range: Tuple[float, float] = (-1.0, 1.0),
) -> None:
    """Save batch ``(B,3,H,W)`` in ``[-1,1]`` as a PNG grid."""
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
    """Train DCGAN; save losses, snapshot grids, ``generator.pt``."""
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

    optimD = optim.Adam(netD.parameters(), lr=lr * 0.5, betas=(beta1, 0.999))
    optimG = optim.Adam(netG.parameters(), lr=lr, betas=(beta1, 0.999))
    criterion = nn.BCEWithLogitsLoss()

    fixed_noise = torch.randn(16, nz, 1, 1, device=device)
    snapshot_epochs_set = set(snapshot_epochs)
    snapshot_buffers: dict[int, torch.Tensor] = {}

    g_losses: List[float] = []
    d_losses: List[float] = []
    real_label = 0.9
    fake_label = 0.0

    print(f"Training on {device} | batches/epoch: {len(dataloader)}")
    start = time.perf_counter()

    for epoch in range(epochs):
        for _i, real_cpu in enumerate(dataloader):
            real_images = real_cpu.to(device)
            b_size = real_images.size(0)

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

            netG.zero_grad()
            label.fill_(real_label)
            output = netD(fakes).view(-1)
            loss_g = criterion(output, label)
            loss_g.backward()
            optimG.step()

            g_losses.append(loss_g.item())
            d_losses.append(loss_d.item())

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
                f"last_D={d_losses[-1]:.4f} last_G={g_losses[-1]:.4f} "
                f"elapsed={elapsed:.0f}s"
            )

    plt.figure(figsize=(10, 5))
    plt.plot(d_losses, label="Discriminator")
    plt.plot(g_losses, label="Generator")
    plt.xlabel("Training iteration")
    plt.ylabel("BCE loss")
    plt.title("Discriminator and Generator loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "gan_losses.png"), dpi=150)
    plt.close()

    with torch.no_grad():
        final_grid = netG(fixed_noise).detach().cpu()
    tensor_to_image_grid(final_grid, nrow=4, path=os.path.join(out_dir, "gan_final_4x4.png"))

    ordered_eps = sorted(snapshot_buffers.keys())
    if ordered_eps:
        row_grids = [
            vutils.make_grid(snapshot_buffers[ep], nrow=4, padding=2, normalize=True, value_range=(-1.0, 1.0))
            for ep in ordered_eps
        ]
        big = torch.cat(row_grids, dim=1)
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
    """Write ``gan_XXXXX.png`` files for FID evaluation."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net_g = CelebA64Generator(nz=nz).to(device)
    net_g.load_state_dict(torch.load(generator_ckpt, map_location=device))
    net_g.eval()
    os.makedirs(out_dir, exist_ok=True)

    n_done = 0
    while n_done < num_images:
        bs = min(batch_size, num_images - n_done)
        z = torch.randn(bs, nz, 1, 1, device=device)
        imgs = net_g(z).cpu()
        for j in range(bs):
            path = os.path.join(out_dir, f"gan_{n_done + j:05d}.png")
            vutils.save_image(imgs[j], path, normalize=True, value_range=(-1.0, 1.0))
        n_done += bs
    print(f"Wrote {num_images} images to {out_dir}")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="CelebA DCGAN training and sampling")
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="Train DCGAN")
    t.add_argument("--celeba_root", type=str, required=True)
    t.add_argument("--out_dir", type=str, default="./outputs/gan")
    t.add_argument("--epochs", type=int, default=50)
    t.add_argument("--batch_size", type=int, default=32)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--num_workers", type=int, default=2)

    g = sub.add_parser("save_images", help="Export PNGs from trained generator")
    g.add_argument("--generator_ckpt", type=str, required=True)
    g.add_argument("--out_dir", type=str, required=True)
    g.add_argument("--num_images", type=int, default=1024)

    return p


def main(argv: Sequence[str] | None = None) -> None:
    argv = argv if argv is not None else sys.argv[1:]
    args = _build_parser().parse_args(argv)

    if args.command == "train":
        train_dcgan(
            args.celeba_root,
            args.out_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            num_workers=args.num_workers,
        )
    elif args.command == "save_images":
        save_gan_images(args.generator_ckpt, args.out_dir, num_images=args.num_images)


if __name__ == "__main__":
    main()
