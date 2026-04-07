#!/usr/bin/env python3
"""
Pre-download Stable Diffusion v1.5 and inpainting weights from Hugging Face (~9 GB total).
From the HW8 directory, either:

    uv run python predownload_stable_diffusion.py

or activate the env first:

    source .venv/bin/activate
    python predownload_stable_diffusion.py

If a model is gated, accept its terms on huggingface.co and run: uv run huggingface-cli login
"""

import torch
from diffusers import StableDiffusionPipeline, StableDiffusionInpaintPipeline

# float16 matches the homework and saves VRAM; use float32 on CPU-only machines.
dtype = torch.float16 if torch.cuda.is_available() else torch.float32

# Text-to-image (~5 GB)
model_id = "runwayml/stable-diffusion-v1-5"
print(f"Downloading text-to-image: {model_id} (dtype={dtype}) ...")
StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype)

# Inpainting (~4 GB)
inpaint_id = "runwayml/stable-diffusion-inpainting"
print(f"Downloading inpainting: {inpaint_id} (dtype={dtype}) ...")
StableDiffusionInpaintPipeline.from_pretrained(inpaint_id, torch_dtype=dtype)

print("Done. Weights are cached under ~/.cache/huggingface/hub/ (unless HF_HOME is set).")
