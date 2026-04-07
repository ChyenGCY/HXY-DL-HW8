#!/usr/bin/env python3
"""
Homework 8 — Task 2 helper: resume DLStudio diffusion training from the
existing 30k EMA checkpoint and continue until the 40k model is saved.

Motivation
----------
In the original workflow, `RunCodeForDiffusion.py` runs indefinitely and prints
lines such as:

    Saving checkpoint at training iteration: 40000

However, if you terminate the job too aggressively, you may see that log line
without the corresponding `ema_0.9999_040000.pt` file actually appearing in
`ExamplesDiffusion/RESULTS/`. This script reuses the DLStudio training script
but:

  * assumes you already have earlier checkpoints, e.g. `ema_0.9999_030000.pt`,
  * lets DLStudio resume from those weights, and
  * stops only after the TARGET checkpoint file is confirmed on disk.

It delegates the actual training to DLStudio's `RunCodeForDiffusion.py`, which
is designed to **resume from the latest EMA checkpoint** in its RESULTS folder
(`ema_0.9999_030000.pt` in your case). It then uses
`run_dlstudio_training_until` in `hw8_task2.py`, which already contains robust
waiting logic to avoid killing DLStudio before the target checkpoint file is
fully written.
"""

from __future__ import annotations

import argparse
import glob
import os
from typing import Sequence

from hw8_task2 import run_dlstudio_training_until


def _list_existing_checkpoints(results_dir: str) -> list[str]:
    """Return sorted EMA checkpoint paths under a DLStudio RESULTS folder."""
    pattern = os.path.join(results_dir, "ema_0.9999_*.pt")
    return sorted(glob.glob(pattern))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "From ema_0.9999_030000.pt, resume DLStudio diffusion training "
            "until ema_0.9999_040000.pt exists."
        )
    )
    p.add_argument(
        "--examples_dir",
        type=str,
        default="./DLStudio-2.5.6/ExamplesDiffusion",
        help="DLStudio ExamplesDiffusion directory containing RunCodeForDiffusion.py",
    )
    p.add_argument(
        "--log_path",
        type=str,
        default="./outputs/task2/diffusion_training_resume.log",
        help="Where to save the resumed training log.",
    )
    return p


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    examples_dir = os.path.abspath(args.examples_dir)
    results_dir = os.path.join(examples_dir, "RESULTS")
    os.makedirs(results_dir, exist_ok=True)

    ckpts = _list_existing_checkpoints(results_dir)
    print("Existing EMA checkpoints in RESULTS/:")
    for path in ckpts:
        print("  ", os.path.basename(path))

    ema_30k = os.path.join(results_dir, "ema_0.9999_030000.pt")
    ema_40k = os.path.join(results_dir, "ema_0.9999_040000.pt")

    # If 40k is already present, do nothing.
    if os.path.isfile(ema_40k):
        print(f"Found existing 40k checkpoint: {ema_40k}")
        return

    if not os.path.isfile(ema_30k):
        msg = (
            f"Expected to find 30k checkpoint at {ema_30k} but it does not exist.\n"
            "Please copy or generate ema_0.9999_030000.pt under RESULTS/ before running this helper."
        )
        raise SystemExit(msg)

    print(
        f"Resuming DLStudio diffusion training in {examples_dir}\n"
        "  from ema_0.9999_030000.pt (assumed by DLStudio)\n"
        "  until iteration 40000 is reached and ema_0.9999_040000.pt is present."
    )
    run_dlstudio_training_until(
        examples_diffusion_dir=examples_dir,
        target_iteration=40000,
        log_path=args.log_path,
    )
    print("Done. Check RESULTS/ for ema_0.9999_040000.pt")


if __name__ == "__main__":
    main()

