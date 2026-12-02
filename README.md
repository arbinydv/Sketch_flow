# SketchFlow

**Artistic style transfer with latent flow matching from sketches.** SketchFlow turns the line-art sketch of any image into a painting in the style of an artist named in a text prompt, e.g. *"a painting by Claude Monet, Impressionism"*. The sketch fixes the composition, the prompt fixes the style.

Master's thesis, LUT University (supervisor: Prof. Zhi-Song Liu).

![One Sargent portrait restyled by SketchFlow under five artist prompts](assets/teaser.jpg)

*A portrait by John Singer Sargent, its line-art sketch, and the same sketch painted by SketchFlow with prompts naming Sargent, Vincent van Gogh, Claude Monet, Pablo Picasso and Rembrandt. The composition follows the sketch; colour, brushwork and texture follow the prompt.*

## Sample results

**Comparison with text-guided and image-guided methods.** Each row restyles a WikiArt painting of artist A as artist B. SketchFlow keeps the layout of the content painting and takes the palette and brushwork of the target artist.

![Comparison of SketchFlow with seven style-transfer methods](assets/comparison.jpg)

**Photographs.** The model is trained only on paintings, but the same pipeline works on MS-COCO photographs, for artists in the training set (blue) and for artist names it has never seen (orange).

![SketchFlow on MS-COCO photographs](assets/photographs.jpg)

## How it works

![SketchFlow architecture](assets/architecture.png)

1. **Sketches.** AniLines extracts a *basic* and a *detail* line-art sketch from the content image.
2. **Latent flow.** The image and both sketches are encoded with the frozen SD-VAE (`stabilityai/sd-vae-ft-mse`) into 4 × 64 × 64 latents. The flow starts at the detail-sketch latent plus Gaussian noise (σ = 1) and is integrated to the painting latent with Euler steps.
3. **Velocity network.** A DiT-B/2 (12 blocks, width 768) predicts the velocity from `[z_t, sketch_basic, sketch_detail]`. The prompt enters through CLIP ViT-L/14: the pooled embedding through adaLN-Zero and the 77 token states through cross-attention.
4. **Two-stage training.**
   - *Stage 1* (50k steps): flow matching on WikiArt paintings and their own sketches.
   - *Stage 2* (3k steps): fine-tuning on style swaps (sketch of artist A + prompt of artist B) with four losses: CLIP directional, supervised contrastive with real paintings, VGG style statistics and instance-normalised VGG content.
5. **Inference.** 25 Euler steps, guidance ω = 1, then the VAE decoder.

<details>
<summary><b>Velocity network and Stage 2 training (diagrams)</b></summary>

![Velocity network](assets/velocity_network.png)

![Stage 2 training](assets/training.jpg)

</details>

## Results (WikiArt test split, 2,444 style swaps)

| Method | Input | FID ↓ | LPIPS ↓ | Edge SSIM ↑ | CLIP-Score ↑ | Style loss ↓ |
|---|---|---|---|---|---|---|
| AdaIN | image | 106.9 | 0.596 | 0.314 | 0.226 | **3.67** |
| WCT | image | 137.8 | 0.654 | 0.286 | 0.225 | 5.10 |
| ArtFlow-AdaIN | image | 97.3 | 0.566 | 0.517 | 0.229 | 8.04 |
| ArtFlow-WCT | image | 93.6 | 0.520 | **0.569** | 0.232 | 5.83 |
| DEADiff | edges + image | 133.1 | 0.701 | 0.343 | 0.213 | 32.65 |
| TxST | text | 105.6 | 0.553 | 0.507 | 0.269 | 8.15 |
| CLIPStyler | text | 118.8 | **0.505** | 0.420 | **0.318** | 15.89 |
| **SketchFlow** | sketch + text | **93.0** | 0.567 | 0.450 | 0.277 | 4.87 |

The definitions of the metrics, the ablations and all figures are in the thesis.

## Installation

Python 3.10 or newer.

```bash
git clone https://github.com/arbinydv/Sketch_flow.git
cd Sketch_flow
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .                                            # the sketchflow package and its dependencies
bash 01_sketch_extraction/aniLines_sketch/setup_anilines.sh   # AniLines line-art model (code + weights)
```

For the evaluation notebooks, install `pip install -e ".[eval]"`; for development, `pip install -e ".[dev]"` and run `pytest -q`.

The SD-VAE and CLIP models are downloaded automatically from Hugging Face on first use. Inference runs on an NVIDIA GPU, Apple Silicon (MPS) or CPU; the CPU is slower but works for a few images.

## Pretrained weights

Download [`weights.zip`](https://drive.google.com/file/d/1l5qfV2Wp9R2IRAX5NASOuohtZ_9BDRRY/view?usp=sharing) (1.2 GB) from Google Drive and unzip it anywhere. It contains:

| File | Use | Size |
|---|---|---|
| `sketchflow_v2_final_ema.pt` | final model: style transfer | 0.64 GB |
| `sketchflow_stage1_50k_ema.pt` | Stage 1 model: only needed to repeat Stage 2 | 0.64 GB |

Each `.pt` file contains the EMA weights and the model settings, and the `.json` file of the same name lists the settings in readable form. You pass the path of a `.pt` file to the code.

## Stylise an image

**Python**

```python
from sketchflow.pipeline import SketchFlowPipeline

pipe = SketchFlowPipeline(checkpoint="path/to/sketchflow_v2_final_ema.pt")
item = pipe.prepare(["photo.jpg"])[0]          # crop to 512 × 512 → AniLines sketches → VAE latents
images = pipe.stylize(item, ["a painting by Claude Monet, Impressionism",
                             "a painting by Rembrandt, Baroque"], gamma=1.0, nfe=25, seed=0)
# images: tensor (2, 3, 512, 512) in [0, 1], one painting per prompt
```

**Command line** (one image, several prompts, saved as one grid)

```bash
python 08_scripts/sketchflow/pipeline.py --checkpoint path/to/sketchflow_v2_final_ema.pt \
    --image photo.jpg \
    --prompt "a painting by Claude Monet, Impressionism" \
    --prompt "a painting by Rembrandt, Baroque" \
    --out result.png
```

Options: `--nfe` sets the number of Euler steps (default 25; 5–10 give almost the same quality and are faster), `--gamma` sets the guidance scale (default 1), and `--seed` fixes the noise, so the same seed gives the same composition for every prompt.

**Prompts.** Use the form *"a painting by {artist}, {movement}"*. The model was trained on 47 artists from 10 movements (Abstract Expressionism, Art Nouveau, Baroque, Cubism, Impressionism, Northern Renaissance, Post-Impressionism, Realism, Romanticism, Symbolism). Other artist names are accepted, but give much weaker styles.

## Retraining

Training needs a GPU with about 40 GB of memory for Stage 1 and 85 GB for Stage 2. Set one folder for data, checkpoints and results:

```bash
export SKETCHFLOW_SCRATCH=/path/to/workdir     # default without it: <repo>/local_scratch
```

**1. Data.** The datasets are not included in this repository. Download WikiArt, then run the notebooks in this order:

| Step | Notebook | Result |
|---|---|---|
| Subset | `02_preprocessing/02_wikiart_subset_10k.ipynb` | 10,524 paintings of 47 artists, 512 × 512 |
| Sketches | `01_sketch_extraction/aniLines_sketch/03_anilines_full_extraction.ipynb` | basic and detail sketch per painting |
| Filter and split | `02_preprocessing/03_build_wikiart_sketch.ipynb` | 10,397 pairs, 80/10/10 split |
| Latents and prompts | `02_preprocessing/04_precompute_latents_clip.ipynb` | `data/wikiart_sketch/latents/{train,val,test}.pt`, `clip_text.pt` |
| MS-COCO (optional) | `02_preprocessing/05_prepare_mscoco_sketches.ipynb` | photographs for the generalisation test |

**2. Stage 1** – flow matching from sketches to their own paintings:

```bash
python 04_training/train_stage1.py --run-name stage1 --steps 50000 --hflip --source-noise 1.0
```

**3. Stage 2** – style-swap fine-tuning from the Stage 1 EMA weights. The model in the thesis is the EMA after 3,000 steps of this 10,000-step schedule:

```bash
python 04_training/train_stage2.py --run-name sketchflow_v2 --init checkpoint \
    --config-run stage1 --init-checkpoint ema_0050000.pt \
    --steps 10000 --swap-start 0 --lr 3e-5 --warmup 200 --aux-warmup 1000 --ema 0.9995 --keep-ema-every 1000
```

To start Stage 2 from the downloaded Stage 1 weights instead, place them as `$SKETCHFLOW_SCRATCH/experiments/stage1/checkpoints/ema_0050000.pt`, with the downloaded `sketchflow_stage1_50k_ema.json` saved as `$SKETCHFLOW_SCRATCH/experiments/stage1/config.json`.

On a Slurm cluster, `04_training/run_stage1.sh` and `run_stage2.sh` submit the same commands as jobs; adapt their `#SBATCH` lines to your cluster.

## Evaluation and ablations

| Folder | Content |
|---|---|
| `06_evaluation/final_test/` | comparison with the seven baselines (five metrics), CLIP t-SNE, visual grids |
| `06_evaluation/ablation_studies/` | losses, conditioning and inputs, guidance scale and steps, sketch extractors, latent vs pixel |
| `06_evaluation/10_benchmark_50x50.ipynb` | benchmark of 50 contents × 50 styles |
| `05_inference/run_benchmark_baselines.py` | runs the baselines (AdaIN, WCT, ArtFlow, DEADiff, TxST, CLIPStyler) on the benchmark |
| `07_experiments/baselines/` | setup of the baselines, whose code is cloned from their own repositories |

## Repository layout

```
01_sketch_extraction/   AniLines setup and the WikiArt sketch extraction notebook
02_preprocessing/       WikiArt subset, sketch filter and split, latents and CLIP prompts; MS-COCO
04_training/            train_stage1.py, train_stage2.py, common.py (shared Stage 2 and evaluation code)
05_inference/           stylise-your-own-images notebook and baseline runners
06_evaluation/          metrics, final test, ablations, benchmark
07_experiments/         run scripts, baseline setup, thesis figures
08_scripts/sketchflow/  package: paths, preprocessing, sketches, encoders, model, pipeline, metrics
tools/                  checkpoint export
assets/                 images used in this README
archive/                earlier development code, not used by the final model
tests/                  fast CPU tests
```

## Acknowledgements

SketchFlow builds on [AniLines](https://github.com/zhenglinpan/AniLines-Anime-Lineart-Extractor) for line-art extraction, the [Stable Diffusion VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse), [CLIP](https://github.com/openai/CLIP), and the DiT architecture of Peebles and Xie.

## Archive

`archive/` holds code from earlier stages of the work that the final model does not use (see `archive/README.md`).
