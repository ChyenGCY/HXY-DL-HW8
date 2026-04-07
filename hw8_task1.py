#!/usr/bin/env python3
"""
Homework 8 — Task 1: DCGAN warm-up on PurdueShapes5GAN (DLStudio DG1).

This helper script:
  - runs DLStudio's ExamplesAdversarialLearning/dcgan_DG1.py
  - copies produced deliverables into a user output folder
  - creates a 4-snapshot panel from generation_animation.gif
  - writes ready-to-edit theory notes for Task 3.1.2
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageSequence


def run_dg1_example(examples_adv_dir: str, log_path: str | None = None) -> None:
    """
    Run DLStudio DG1 example script (30 epochs configured in script by default).
    """
    examples_dir = os.path.abspath(examples_adv_dir)
    script = os.path.join(examples_dir, "dcgan_DG1.py")
    if not os.path.isfile(script):
        raise FileNotFoundError(f"Missing script: {script}")

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    cmd = [sys.executable, script]

    print(f"Running: {' '.join(cmd)}")
    with subprocess.Popen(
        cmd,
        cwd=examples_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    ) as proc:
        fh = open(log_path, "w", encoding="utf-8") if log_path else None
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="")
                if fh is not None:
                    fh.write(line)
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"dcgan_DG1.py failed with code {rc}")
        finally:
            if fh is not None:
                fh.close()


def copy_dg1_results(examples_adv_dir: str, out_dir: str) -> str:
    """
    Copy ExamplesAdversarialLearning/results_DG1 into out_dir/results_DG1.
    """
    examples_dir = os.path.abspath(examples_adv_dir)
    src = os.path.join(examples_dir, "results_DG1")
    if not os.path.isdir(src):
        raise FileNotFoundError(
            f"Missing {src}. Run DG1 first or check script output folder."
        )
    dst = os.path.join(os.path.abspath(out_dir), "results_DG1")
    os.makedirs(os.path.abspath(out_dir), exist_ok=True)
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    return dst


def make_four_snapshots_from_gif(gif_path: str, out_path: str) -> None:
    """
    Build a 1x4 snapshot panel from generation_animation.gif.
    Picks evenly spaced frames to show progression (e.g., early→late training).
    """
    if not os.path.isfile(gif_path):
        raise FileNotFoundError(gif_path)
    gif = Image.open(gif_path)
    frames = [frm.copy().convert("RGB") for frm in ImageSequence.Iterator(gif)]
    if len(frames) < 4:
        raise ValueError(f"Need at least 4 frames in GIF, found {len(frames)}")

    idxs = [0, len(frames) // 3, (2 * len(frames)) // 3, len(frames) - 1]
    picks = [frames[i] for i in idxs]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    labels = ["snapshot-1", "snapshot-2", "snapshot-3", "snapshot-4"]
    for ax, im, lab in zip(axes, picks, labels):
        ax.imshow(np.asarray(im))
        ax.axis("off")
        ax.set_title(lab, fontsize=10)
    fig.suptitle("DG1 Generator evolution (4 snapshots from training animation)", fontsize=11)
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def write_task1_notes(out_dir: str) -> str:
    """
    Write ready-to-edit explanations for Task 3.1.2.
    """
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "task1_theory_notes.txt")
    text = """Task 3.1.2 — Draft notes (edit to your own wording)

1) Generator architecture and spatial trace:
The DG1 generator starts from noise shaped (B,100,1,1). It uses ConvTranspose2d layers:
- 1x1 -> 4x4 with k=4,s=1,p=0
- 4x4 -> 8x8 with k=4,s=2,p=1
- 8x8 -> 16x16 with k=4,s=2,p=1
- 16x16 -> 32x32 with k=4,s=2,p=1
- 32x32 -> 64x64 with k=4,s=2,p=1
with channel flow 100->512->256->128->64->3. The output uses Tanh so image values are in [-1,1],
matching the dataset normalization used in DCGAN training.

2) Minimax game / targets:
For discriminator updates, there are two phases in each iteration:
- Real images: target label = 1
- Fake images from G(z): target label = 0
This trains D to distinguish true dataset samples from generated samples.
For generator update, D(G(z)) is compared against target label = 1. This means G is trained
to produce images that D classifies as real, i.e., to fool D.

3) Why fakes.detach() for discriminator-on-fakes:
When training D with fake images, fakes.detach() breaks gradient flow into G. So backprop updates
only D parameters in that phase. If detach() is removed, gradients from D's fake-loss also flow
into G during D step, mixing objectives and destabilizing the alternating min-max updates.
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def validate_task1_outputs(results_dir: str) -> List[str]:
    """
    Validate presence of expected files from DG1 run.
    """
    expected = [
        "gen_and_disc_loss_training.png",
        "real_vs_fake_images.png",
        "generation_animation.gif",
    ]
    missing: List[str] = []
    for name in expected:
        p = os.path.join(results_dir, name)
        if not os.path.isfile(p):
            missing.append(name)
    return missing


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="HW8 Task 1 helper")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="Run DLStudio DG1 and prepare deliverables")
    r.add_argument(
        "--examples_adv_dir",
        type=str,
        default="./DLStudio-2.5.6/ExamplesAdversarialLearning",
    )
    r.add_argument("--out_dir", type=str, default="./outputs/task1")
    r.add_argument("--log_path", type=str, default="./outputs/task1/dg1_train.log")

    c = sub.add_parser("collect", help="Collect existing DG1 outputs without rerunning")
    c.add_argument(
        "--examples_adv_dir",
        type=str,
        default="./DLStudio-2.5.6/ExamplesAdversarialLearning",
    )
    c.add_argument("--out_dir", type=str, default="./outputs/task1")

    return p


def _collect_and_postprocess(examples_adv_dir: str, out_dir: str) -> None:
    dst_results = copy_dg1_results(examples_adv_dir, out_dir)
    missing = validate_task1_outputs(dst_results)
    if missing:
        raise FileNotFoundError(
            f"Missing expected DG1 output files in {dst_results}: {missing}"
        )
    gif_path = os.path.join(dst_results, "generation_animation.gif")
    snap_path = os.path.join(dst_results, "generator_snapshots_4panel.png")
    make_four_snapshots_from_gif(gif_path, snap_path)
    notes = write_task1_notes(os.path.abspath(out_dir))
    print(f"Collected results at: {dst_results}")
    print(f"Created snapshot panel: {snap_path}")
    print(f"Wrote notes file: {notes}")


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv if argv is not None else sys.argv[1:])
    if args.command == "run":
        os.makedirs(os.path.abspath(args.out_dir), exist_ok=True)
        run_dg1_example(args.examples_adv_dir, args.log_path)
        _collect_and_postprocess(args.examples_adv_dir, args.out_dir)
    elif args.command == "collect":
        os.makedirs(os.path.abspath(args.out_dir), exist_ok=True)
        _collect_and_postprocess(args.examples_adv_dir, args.out_dir)


if __name__ == "__main__":
    main()
