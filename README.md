# Homework 8 — Deep Learning (diffusion, GANs, Stable Diffusion)

Course homework code and report: DCGAN warm-up, diffusion noise schedule, CelebA GAN + FID, Stable Diffusion text-to-face and inpainting.

## Setup

This project uses **[uv](https://github.com/astral-sh/uv)** (`pyproject.toml`, `uv.lock`).

```bash
cd gcy   # or your clone directory
uv sync
```

**DLStudio** is **not** included in this repository (see `.gitignore`). If you need it for Task 1/2 (e.g. `ExamplesAdversarialLearning/dcgan_DG1.py`, `ExamplesDiffusion`), install the course **DLStudio** package separately and point `hw8_task1.py` / notebooks at your local `ExamplesAdversarialLearning` or `ExamplesDiffusion` directory. `hw8_task3.py` only imports DLStudio’s diffusion helpers when available (`GenerativeDiffusion`); otherwise use your own checkpoints with the same API or skip that subcommand.

**After clone:** add local **datasets** (CelebA, PurdueShapes, etc.), **diffusion checkpoints** (`.pt` from the course), and **Hugging Face** weights for Stable Diffusion—the repo does **not** commit those (see `.gitignore`).

## Code included in this repository

| Component | Paths |
|-----------|--------|
| **Main homework scripts** | `hw8_task1.py` … `hw8_task4.py` |
| **Notebooks** | `hw8_task1.ipynb` … `hw8_task4.ipynb`, `hw8_run_all.ipynb` |
| **Orchestration / helpers** | `predownload_stable_diffusion.py` (optional prefetch) |
| **Report** | `hw8_report.md` (and optionally `hw8_report.pdf`) |
| **Submission bundle** | `submission_code/` — `noise_schedule.py`, `gan.py`, `fid_eval.py`, `run_stable_diffusion.py`, `inpainting.py`, `requirements.txt`, `README.md` |
| **Project config** | `pyproject.toml`, `uv.lock`, `.python-version` |
| **Report figures** | `outputs/` — PNG/GIF referenced in `hw8_report.md` (bulk generated sets are ignored) |

**Not included:** virtualenvs, datasets, model weights (`*.pt`, etc.), Hugging Face cache, and **DLStudio** (ignored so a local copy is never pushed by mistake).

## Layout

| Path | Description |
|------|-------------|
| `hw8_task*.py` / `hw8_task*.ipynb` | Task scripts and notebooks |
| `hw8_report.md` | Report (source) |
| `submission_code/` | Course submission layout |
| `outputs/` | Report figures for `hw8_report.md` |

## Publish to GitHub

```bash
git add .
git status   # review: no .venv, no DLStudio-2.5.6, no *.pt, no data/
git commit -m "Initial commit: HW8 code and report"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git push -u origin main
```

If GitHub rejects a file over **100 MB**, remove it from history or use [Git LFS](https://git-lfs.github.com/).

## License

Course materials follow your institution’s policy; add a `LICENSE` file if you need an explicit open-source license for your own code.
