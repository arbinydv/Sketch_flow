# SketchFlow

Image style transfer with latent flow matching, conditioned on AniLines sketches and CLIP text prompts.
Master's thesis, LUT University (supervisor: Prof. Zhi-Song Liu).

One code base for **CSC Roihu** (training, data preparation, batch inference) and **your laptop** (editing,
tests, small-scale inference). The folder layout is the same as `/projappl/project_2009907/sketch_flow/`, and
`08_scripts/sketchflow/paths.py` picks the right paths automatically:

| | Code root | Data / checkpoints / results root |
|---|---|---|
| CSC Roihu | `/projappl/project_2009907/sketch_flow` | `/scratch/project_2009907/sketch_flow` |
| Laptop | this repository | `<repo>/local_scratch` (git-ignored) |
| Override | `SKETCHFLOW_PROJAPPL` | `SKETCHFLOW_SCRATCH` |

## Layout

```
01_sketch_extraction/   AniLines extraction notebook (AniLines code + weights are not in git)
02_preprocessing/       WikiArt subset → QC/split → latents + CLIP; MS-COCO pool for unseen inputs
03_models/              (reserved)
04_training/            train_sketchflow.py (model + training, single source of the DiT), run_train.sh (Slurm)
05_inference/           compare runs, style swap, stylise any image
06_evaluation/          (full evaluation: FID, KID, LPIPS, style loss)
07_experiments/         one-off experiment notebooks
08_scripts/sketchflow/  shared package: paths, preprocess, sketch, encoders, model, pipeline, metrics
08_scripts/run_notebook_gpu.sh   run any notebook as a Slurm GPU job
tools/                  export_ema.py (CSC), fetch_from_csc.sh (laptop)
tests/                  fast CPU tests (no data needed)
```

## Laptop setup (PyCharm)

```bash
git clone <your-repo-url> sketch_flow && cd sketch_flow
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"                                 # installs the sketchflow package in editable mode
pytest -q                                               # 5 fast checks, no data needed
```

In PyCharm:
1. **File → Open** the repository folder.
2. Settings → Python Interpreter → use `.venv`.
3. Right-click `08_scripts` → **Mark Directory as → Sources Root**. Do the same for `04_training`, so imports resolve in the editor.
4. Optional: copy `.env.example` to `.env` and add it to your run configurations.

**Local inference** needs a trained model, which stays on CSC. Fetch a small copy:

```bash
# on CSC, once per run: an inference-only fp16 copy (~320 MB instead of ~2 GB)
python /projappl/project_2009907/sketch_flow/tools/export_ema.py main_b2_noise
# on the laptop: checkpoint + prompt embeddings + AniLines weights (+ the MS-COCO pool)
bash tools/fetch_from_csc.sh main_b2_noise
python 08_scripts/sketchflow/pipeline.py --image my_photo.jpg \
    --prompt "a painting by Claude Monet, Impressionism" --out local_scratch/results/test.png
```

Laptop inference runs on CPU or Apple MPS: a few images × 10 styles take minutes, not seconds. Training and
anything over the full dataset stays on CSC.

## Keeping laptop and CSC in sync (git)

Edit on the laptop, push, pull on CSC. Data and checkpoints never travel through git.

```bash
# laptop
git add -A && git commit -m "style swap: add γ = 5" && git push

# CSC (login node)
cd /projappl/project_2009907/sketch_flow && git pull
```

**One-time switch of the existing CSC folder to this repository.** This keeps every untracked file, such as the
AniLines folder and any notebook outputs:

```bash
cd /projappl/project_2009907/sketch_flow
git init -b main && git remote add origin <your-repo-url> && git fetch origin
git reset origin/main          # index = repository; working files untouched
git status                     # review: files that differ from the repository are listed as modified
git checkout -- .              # take the repository versions of tracked files (after reviewing)
```

Use a **private** GitHub or GitLab repository. On CSC, pulling over HTTPS with a personal access token, or with
an SSH deploy key, is enough.

## Running on CSC

```bash
S=/projappl/project_2009907/sketch_flow
sbatch --job-name=main_b2_noise --time=05:30:00 $S/04_training/run_train.sh --run-name main_b2_noise --source-noise 1.0
sbatch --partition=gputest --time=00:15:00 --job-name=style_swap $S/08_scripts/run_notebook_gpu.sh $S/05_inference/03_style_swap.ipynb
```

## Using the package

```python
from sketchflow.pipeline import SketchFlowPipeline
pipe = SketchFlowPipeline("main_b2_noise")                  # loads the trained run
item = pipe.prepare(["photo.jpg"])[0]                         # crop 512 → AniLines basic + detail → VAE latents
images = pipe.stylize(item, ["a painting by Rembrandt, Baroque"], gamma=1.0, seed=0)
```

The preprocessing in `sketchflow/` is the same code that built the WikiArt training data, so any new image is
prepared exactly like the training inputs.
