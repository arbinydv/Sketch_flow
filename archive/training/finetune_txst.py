"""Stage 2b - contrastive artist-alignment fine-tune of a trained SketchFlow run.

Follows TxST (Liu et al. 2022, arXiv:2202.13562), CLAST (Liu et al. 2024, arXiv:2410.09566) and
Prof. Liu's anchor idea, all in CLIP ViT-L/14 space (the architecture's text encoder):

    T = E_T(artist name)          anchor;  b = E_I(real painting) - T,  a = E_I(output) - T
    a ∥ b                         the output sits around the name like the artist's paintings
    (x - P)^2 << (x - V)^2        nearer the target artist's cluster than any other artist's

Each step has two branches:
  1. matched  - plan §5 flow-matching loss on the painting's own prompt, CFG null condition p = 0.15
                (+ sketch dropout). Keeps reconstruction and the γ ablation meaningful.
  2. swapped  - sketch of artist A, prompt of artist B. The ODE is integrated without gradient to a
                random t_k in [0.3, 0.8], then with gradient through the last --grad-steps Euler steps
                to t = 1 (DRaFT-K). The real endpoint is decoded by the frozen SD-VAE and scored:
                  anchor   a ∥ b around the name (hinge to the artist's own typical cosine)    [Prof. Liu]
                  proto    cross-entropy over all artists: painting centroids + names         [TxST Eq. 2]
                  supcon   outputs + real paintings of the same artist are positives          [CLAST Eq. 4-5]
                  dir_text image change follows the name change                               [TxST Eq. 4]
                  clip_f   small pull to one real painting of the target artist               [TxST Eq. 6]
                  gram     VGG-19 Gram matrices vs a real painting of the target artist       [CLAST Eq. 6]
                  content  VGG-19 relu4_1 features stay those of the source painting           [TxST/AdaIN L_c]
                CLIP losses use the mean over random crops (CLIPstyler), which makes them hard to game.

Loss sets (--loss-set): A = anchor + proto;  B = A + supcon;  C = B + dir_text + clip_f + gram;
                        D = C + content (added after A/B/C: the Aivazovsky prompt replaced the content).

Evaluation also reports content_dist (VGG-19 relu4_1 MSE between sampled outputs and their source paintings;
lower = content kept). --eval-only <checkpoint> evaluates one existing checkpoint of --run-name and writes
experiments/<run-name>/eval_<checkpoint stem>.json (used to put A/B/C and the base on the same metrics).

Checkpoint selection is done on SAMPLED outputs (25-step Euler, γ = 1, fixed val sketches with swapped
prompts), never on training-branch numbers: ema_best.pt maximises mean(artist acc, name acc, nearer-target
rate) while the val flow-matching loss stays within 10 % of the base model.

Inputs : experiments/<base-run>/{config.json, checkpoints/<base-checkpoint>}, data/wikiart_sketch/latents
Outputs: experiments/<run-name>/ config.json, metrics_train.csv, metrics_eval.csv, base_eval.json,
         artist_anchor_stats.csv, samples/, checkpoints/{last.pt, ema_best.pt, ema_<step>.pt, ema_final.pt}
         (EMA checkpoints load with sketchflow.model.load_run like any other run)
Resumable: re-running with the same --run-name continues from checkpoints/last.pt.

Usage (Slurm): see run_finetune.sh in this folder.
"""

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SCRATCH_ROOT = Path(os.environ.get("SKETCHFLOW_SCRATCH", "/scratch/project_2009907/sketch_flow"))
DATA_DIR = SCRATCH_ROOT / "data" / "wikiart_sketch"
LATENT_DIR = DATA_DIR / "latents"
CACHE_DIR = DATA_DIR / "cache"
EXPERIMENT_DIR = SCRATCH_ROOT / "experiments"
os.environ.setdefault("HF_HOME", str(SCRATCH_ROOT / "hf_cache"))
os.environ.setdefault("TORCH_HOME", str(SCRATCH_ROOT / "hf_cache" / "torch"))

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_sketchflow as tsf  # noqa: E402  (model, data, sampler: single source)

CLIP_ID = "openai/clip-vit-large-patch14"
VAE_SCALE = 0.18215
LOSS_SETS = {"A": ("anchor", "proto"),
             "B": ("anchor", "proto", "supcon"),
             "C": ("anchor", "proto", "supcon", "dir_text", "clip_f", "gram"),
             "D": ("anchor", "proto", "supcon", "dir_text", "clip_f", "gram", "content")}
DEFAULT_WEIGHTS = {"anchor": 0.20, "proto": 0.25, "supcon": 0.20, "dir_text": 0.10, "clip_f": 0.05, "gram": 0.20,
                   "content": 0.30}
GRID_ARTIST_KEYS = ("picasso", "leger", "aivazovsky", "cezanne", "monet")
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
VGG_LAYERS = {3: "relu1_2", 8: "relu2_2", 17: "relu3_4", 20: "relu4_1"}


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
def parse_args(argv=None) -> argparse.Namespace:
    """Command-line options (defaults: thesis_experiment_plan.md §2, v3 settings)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add = parser.add_argument
    add("--run-name", required=True, help="output folder under experiments/")
    add("--base-run", default="main_b2_noise", help="trained run to start from (E2)")
    add("--base-checkpoint", default="ema_0025000.pt", help="E2 val loss is lowest near 20k; 100k is overfitted")
    add("--loss-set", choices=sorted(LOSS_SETS), default="C")
    add("--weights", default="", help="override loss weights, e.g. 'anchor=0.3,gram=0.1'")
    add("--steps", type=int, default=3_000)
    add("--lr", type=float, default=2e-5)
    add("--warmup", type=int, default=200)
    add("--grad-clip", type=float, default=1.0)
    add("--ema", type=float, default=0.9995)
    add("--cfg-dropout", type=float, default=0.15)
    add("--sketch-dropout", type=float, default=0.3)
    add("--fm-batch", type=int, default=32, help="matched (own-prompt) pairs per step")
    add("--movements", type=int, default=4, help="swapped batch: movements × 2 artists × 2 sketches")
    add("--refs-per-artist", type=int, default=2, help="real paintings per target artist (CLAST positives)")
    add("--grad-steps", type=int, default=3, help="differentiable Euler steps from t_k to 1")
    add("--rollout-nfe", type=int, default=8, help="no-grad Euler steps per unit time before t_k")
    add("--t-min", type=float, default=0.3)
    add("--t-max", type=float, default=0.8)
    add("--clip-crops", type=int, default=4)
    add("--tau", type=float, default=0.07)
    add("--name-logit-scale", type=float, default=100.0)
    add("--aux-warmup", type=int, default=500, help="linear ramp of the swapped-branch losses")
    add("--norm-freeze", type=int, default=200, help="loss scales are fixed after this many steps")
    add("--log-every", type=int, default=50)
    add("--eval-every", type=int, default=500)
    add("--eval-sketches", type=int, default=64)
    add("--val-samples", type=int, default=256)
    add("--sample-every", type=int, default=1_000)
    add("--ckpt-every", type=int, default=500)
    add("--keep-ema-every", type=int, default=5_000)
    add("--seed", type=int, default=0)
    add("--no-bf16", action="store_true")
    add("--time-left", default="", help="Slurm time left (squeue %%L); save and stop before it runs out")
    add("--stop-margin-min", type=float, default=15.0)
    add("--smoke", action="store_true", help="30-step test: plumbing, timing, memory")
    add("--eval-only", default="", help="checkpoint file of --run-name to evaluate (no training)")
    args = parser.parse_args(argv)
    if args.smoke:
        args.steps, args.log_every, args.eval_every, args.sample_every = 30, 5, 15, 30
        args.ckpt_every, args.keep_ema_every, args.aux_warmup, args.norm_freeze = 15, 0, 10, 10
        args.eval_sketches, args.val_samples, args.warmup = 8, 16, 5
        args.stop_margin_min = min(args.stop_margin_min, 3.0)
    args.weights = parse_weights(args.weights)
    return args


def parse_weights(text: str) -> Dict[str, float]:
    """'anchor=0.3,gram=0.1' → DEFAULT_WEIGHTS with those entries replaced."""
    weights = dict(DEFAULT_WEIGHTS)
    for item in filter(None, (part.strip() for part in text.split(","))):
        name, value = item.split("=")
        if name not in weights:
            raise ValueError(f"unknown loss '{name}'; choose from {list(weights)}")
        weights[name] = float(value)
    return weights


# ─────────────────────────────────────────────────────────────────────────────
# Frozen networks (SD-VAE decoder, CLIP ViT-L/14, VGG-19) and encoder helpers
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Frozen:
    """Frozen networks used by the swapped-branch losses and the evaluation."""

    vae: torch.nn.Module
    clip: torch.nn.Module
    tokenizer: object
    vgg: torch.nn.Module


def load_frozen(device: torch.device) -> Frozen:
    """Load the frozen networks (cached under scratch/hf_cache)."""
    import torchvision
    from diffusers import AutoencoderKL
    from transformers import CLIPModel, CLIPTokenizer

    vae = AutoencoderKL.from_pretrained(tsf.VAE_ID).to(device).eval().requires_grad_(False)
    try:
        vae.enable_gradient_checkpointing()          # gradients flow through the decoder into z
    except Exception as error:  # noqa: BLE001  (older diffusers)
        print(f"[warn] VAE gradient checkpointing unavailable: {error}")
    clip = CLIPModel.from_pretrained(CLIP_ID).to(device).eval().requires_grad_(False)
    tokenizer = CLIPTokenizer.from_pretrained(CLIP_ID)
    vgg = torchvision.models.vgg19(weights=torchvision.models.VGG19_Weights.IMAGENET1K_V1).features[:21]
    return Frozen(vae, clip, tokenizer, vgg.to(device).eval().requires_grad_(False))


def decode(frozen: Frozen, latents: torch.Tensor) -> torch.Tensor:
    """Scaled SD latents → images in [-1, 1] (differentiable)."""
    return frozen.vae.decode(latents / VAE_SCALE).sample.clamp(-1, 1)


def uint8_to_m11(images: torch.Tensor) -> torch.Tensor:
    """uint8 images → float in [-1, 1]."""
    return images.float() / 127.5 - 1.0


def clip_image(frozen: Frozen, images_m11: torch.Tensor) -> torch.Tensor:
    """Unit-length projected CLIP image embedding (same space as the a/b probe)."""
    x = F.interpolate((images_m11.float() + 1) / 2, size=224, mode="bicubic", align_corners=False, antialias=True)
    x = (x - CLIP_MEAN.to(x.device)) / CLIP_STD.to(x.device)
    pooled = frozen.clip.vision_model(pixel_values=x).pooler_output
    return F.normalize(frozen.clip.visual_projection(pooled).float(), dim=-1)


def clip_image_augmented(frozen: Frozen, images_m11: torch.Tensor, crops: int) -> torch.Tensor:
    """Mean embedding over random resized crops (scale 0.6-1) with flips (CLIPstyler-style)."""
    if crops <= 1:
        return clip_image(frozen, images_m11)
    size, views = images_m11.shape[-1], []
    for _ in range(crops):
        crop = int(size * random.uniform(0.6, 1.0))
        top, left = random.randint(0, size - crop), random.randint(0, size - crop)
        view = images_m11[..., top:top + crop, left:left + crop]
        views.append(view.flip(-1) if random.random() < 0.5 else view)
    return F.normalize(torch.stack([clip_image(frozen, view) for view in views]).mean(0), dim=-1)


@torch.no_grad()
def clip_text(frozen: Frozen, texts: List[str], device: torch.device) -> torch.Tensor:
    """Unit-length projected CLIP text embedding."""
    tokens = frozen.tokenizer(texts, padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
    pooled = frozen.clip.text_model(input_ids=tokens.input_ids, attention_mask=tokens.attention_mask).pooler_output
    return F.normalize(frozen.clip.text_projection(pooled).float(), dim=-1)


def vgg_features(frozen: Frozen, images_m11: torch.Tensor, size: int = 256) -> Dict[str, torch.Tensor]:
    """VGG-19 activations at relu1_2, relu2_2, relu3_4, relu4_1."""
    x = F.interpolate((images_m11.float() + 1) / 2, size=size, mode="bilinear", align_corners=False, antialias=True)
    x = (x - IMNET_MEAN.to(x.device)) / IMNET_STD.to(x.device)
    features = {}
    for index, layer in enumerate(frozen.vgg):
        x = layer(x)
        if index in VGG_LAYERS:
            features[VGG_LAYERS[index]] = x.float()
    return features


# ─────────────────────────────────────────────────────────────────────────────
# Data: pixel bank, CLIP bank, artists and their anchor statistics
# ─────────────────────────────────────────────────────────────────────────────
def build_pixel_bank(split: str, image_ids: List[str], size: int = 256) -> torch.Tensor:
    """uint8 (N, 3, size, size) of the original paintings, cached on scratch."""
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image

    cache_file = CACHE_DIR / f"pixels_{split}_{size}.pt"
    if cache_file.exists():
        bank = torch.load(cache_file)
        if bank.shape[0] == len(image_ids):
            return bank

    def load(image_id: str) -> torch.Tensor:
        image = Image.open(DATA_DIR / split / image_id / "original.png").convert("RGB")
        return torch.from_numpy(np.asarray(image.resize((size, size), Image.LANCZOS)).copy()).permute(2, 0, 1)

    with ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 4)) as pool:
        bank = torch.stack(list(pool.map(load, image_ids)))
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(bank, cache_file)
    return bank


@torch.no_grad()
def clip_bank(frozen: Frozen, pixels: torch.Tensor, name: str, device: torch.device, use_bf16: bool,
              batch: int = 128) -> torch.Tensor:
    """CLIP embeddings of a uint8 pixel bank, cached on scratch."""
    cache_file = CACHE_DIR / f"clip_vitl14_proj_{name}.pt"
    if cache_file.exists():
        cached = torch.load(cache_file, map_location=device)
        if cached.shape[0] == pixels.shape[0]:
            return cached.float()
    out = []
    for start in range(0, pixels.shape[0], batch):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out.append(clip_image(frozen, uint8_to_m11(pixels[start:start + batch].to(device))).float())
    out = torch.cat(out)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(out, cache_file)
    return out


def split_prompt(prompt: str) -> Tuple[str, str]:
    """'a painting by X, Style' → (X, Style)."""
    artist, _, style = prompt.removeprefix("a painting by ").rpartition(", ")
    return artist, style


@dataclass
class Artists:
    """Classes (training prompts), artists, movements and the artist clusters around their names."""

    prompts: List[str]
    names: List[str]
    artist_of_class: torch.Tensor          # (classes,)
    classes_of_style: Dict[int, List[int]]
    train_artist: torch.Tensor             # (train,)
    val_artist: torch.Tensor               # (val,)
    indices_of_artist: List[torch.Tensor]
    name_t: torch.Tensor                   # (artists, d) anchor T
    centroid: torch.Tensor                 # (artists, d) painting centroid P
    anchor_dir: torch.Tensor               # (artists, d) mean direction of b = P - T
    target_cos: torch.Tensor               # (artists,) typical cos(b, mu) of real paintings
    name_weight: torch.Tensor              # (artists,) reliability of the name anchor (0..1)


def build_artists(prompts: List[str], train, val, train_e: torch.Tensor, val_e: torch.Tensor,
                  frozen: Frozen, device: torch.device) -> Artists:
    """Artist structures and anchor statistics from the train split (name reliability from val)."""
    names = sorted({split_prompt(p)[0] for p in prompts})
    styles = sorted({split_prompt(p)[1] for p in prompts})
    artist_of_class = torch.tensor([names.index(split_prompt(p)[0]) for p in prompts], device=device)
    style_of_class = [styles.index(split_prompt(p)[1]) for p in prompts]
    classes_of_style = {s: [c for c in range(len(prompts)) if style_of_class[c] == s] for s in range(len(styles))}
    train_artist = artist_of_class[train.prompt_index]
    val_artist = artist_of_class[val.prompt_index]
    count = len(names)

    name_t = clip_text(frozen, names, device)
    centroid = torch.zeros(count, train_e.shape[1], device=device).index_add_(0, train_artist, train_e)
    offsets = train_e - name_t[train_artist]
    direction = F.normalize(torch.zeros_like(centroid).index_add_(0, train_artist, offsets), dim=-1)
    cos_b = (F.normalize(offsets, dim=-1) * direction[train_artist]).sum(-1)
    per_artist = torch.bincount(train_artist, minlength=count).clamp(min=1).float()
    target_cos = torch.zeros(count, device=device).index_add_(0, train_artist, cos_b) / per_artist

    predicted = (val_e @ name_t.T).argmax(1)
    name_acc = torch.stack([(predicted[val_artist == a] == a).float().mean() if (val_artist == a).any()
                            else torch.tensor(0.0, device=device) for a in range(count)])
    name_weight = ((name_acc - 0.3) / 0.4).clamp(0, 1)      # 0 below 30 % val accuracy, 1 above 70 %
    return Artists(prompts, names, artist_of_class, classes_of_style, train_artist, val_artist,
                   [torch.where(train_artist == a)[0] for a in range(count)], name_t,
                   F.normalize(centroid, dim=-1), direction, target_cos, name_weight)


# ─────────────────────────────────────────────────────────────────────────────
# Losses
# ─────────────────────────────────────────────────────────────────────────────
def loss_anchor(art: Artists, e_out: torch.Tensor, artist: torch.Tensor) -> torch.Tensor:
    """a ∥ b: the offset from the name anchor points like the artist's real paintings (hinge)."""
    cos_a = (F.normalize(e_out - art.name_t[artist], dim=-1) * art.anchor_dir[artist]).sum(-1)
    return F.relu(art.target_cos[artist] - cos_a).mean()


def loss_proto(art: Artists, e_out: torch.Tensor, artist: torch.Tensor, tau: float, name_scale: float) -> torch.Tensor:
    """(x − P)² << (x − V)²: centroid cross-entropy + reliability-weighted name cross-entropy."""
    image_term = F.cross_entropy(e_out @ art.centroid.T / tau, artist)
    name_ce = F.cross_entropy(e_out @ art.name_t.T * name_scale, artist, reduction="none")
    weight = art.name_weight[artist]
    return image_term + (weight * name_ce).sum() / weight.sum().clamp(min=1e-6)


def loss_supcon(e_out: torch.Tensor, artist: torch.Tensor, e_real: torch.Tensor, artist_real: torch.Tensor,
                tau: float) -> torch.Tensor:
    """CLAST supervised contrastive loss; anchors = outputs, candidates = other outputs + real paintings."""
    candidates, labels = torch.cat([e_out, e_real]), torch.cat([artist, artist_real])
    logits = e_out @ candidates.T / tau
    self_mask = torch.zeros_like(logits, dtype=torch.bool)
    self_mask[:, :len(e_out)] = torch.eye(len(e_out), dtype=torch.bool, device=e_out.device)
    logits = logits.masked_fill(self_mask, float("-inf"))
    positives = (artist[:, None] == labels[None, :]) & ~self_mask
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    return -(log_prob.masked_fill(~positives, 0.0).sum(1) / positives.sum(1).clamp(min=1)).mean()


def loss_dir_text(art: Artists, e_out: torch.Tensor, e_input: torch.Tensor, artist_target: torch.Tensor,
                  artist_source: torch.Tensor) -> torch.Tensor:
    """TxST directional loss: E_I(out) − E_I(input) parallel to T_target − T_source."""
    d_text = art.name_t[artist_target] - art.name_t[artist_source]
    valid = d_text.norm(dim=-1) > 1e-6
    if not valid.any():
        return e_out.sum() * 0.0
    d_image = F.normalize(e_out[valid] - e_input[valid], dim=-1)
    return (1 - (d_image * F.normalize(d_text[valid], dim=-1)).sum(-1)).mean()


def loss_clip_f(e_out: torch.Tensor, e_reference: torch.Tensor) -> torch.Tensor:
    """TxST CLIP-feature loss to one real painting of the target artist."""
    return (e_out - e_reference).pow(2).sum(-1).mean()


def gram(feature: torch.Tensor) -> torch.Tensor:
    """Normalised Gram matrix (B, C, C)."""
    batch, channels, height, width = feature.shape
    flat = feature.reshape(batch, channels, height * width)
    return flat @ flat.transpose(1, 2) / (channels * height * width)


def loss_gram(features_out: Dict[str, torch.Tensor], features_ref: Dict[str, torch.Tensor]) -> torch.Tensor:
    """CLAST style loss: L1 between Gram matrices at four VGG layers."""
    return sum(F.l1_loss(gram(features_out[k]), gram(features_ref[k])) for k in features_out)


def loss_content(features_out: Dict[str, torch.Tensor], features_source: Dict[str, torch.Tensor]) -> torch.Tensor:
    """TxST / AdaIN content loss: MSE of VGG-19 relu4_1 features to the source painting (structure, not colour)."""
    return F.mse_loss(features_out["relu4_1"], features_source["relu4_1"])


class LossNormaliser:
    """Divide each loss by its typical magnitude, measured over the first `freeze_after` steps, then fixed.
    (A running scale amplifies a loss that has saturated near zero and blows up the gradients.)"""

    def __init__(self, freeze_after: int, momentum: float = 0.95):
        self.freeze_after, self.momentum, self.scale = freeze_after, momentum, {}

    def __call__(self, name: str, value: torch.Tensor, step: int) -> torch.Tensor:
        current = float(value.detach())
        if step < self.freeze_after or name not in self.scale:
            previous = self.scale.get(name, current)
            self.scale[name] = self.momentum * previous + (1 - self.momentum) * current
        return value / max(self.scale[name], 1e-6)


# ─────────────────────────────────────────────────────────────────────────────
# Fine-tune state and the two branches
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Context:
    """Everything a training step needs."""

    args: argparse.Namespace
    base_args: argparse.Namespace
    device: torch.device
    use_bf16: bool
    train: object
    val: object
    frozen: Frozen
    art: Artists
    train_e: torch.Tensor
    val_e: torch.Tensor
    train_pix: torch.Tensor
    val_pix: torch.Tensor
    active: Tuple[str, ...]

    def autocast(self):
        """bf16 autocast on GPU, no-op otherwise."""
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16)


def drop_sketch(sketch: Optional[torch.Tensor], probability: float) -> Optional[torch.Tensor]:
    """Zero the sketch reference channels per sample with the given probability."""
    if sketch is None or probability <= 0:
        return sketch
    keep = (torch.rand(sketch.shape[0], 1, 1, 1, device=sketch.device) >= probability).float()
    return sketch * keep


def matched_loss(ctx: Context, model: torch.nn.Module) -> torch.Tensor:
    """Plan §5 flow matching on own prompts with the CFG null condition (p = cfg_dropout)."""
    args = ctx.args
    index = torch.randint(0, ctx.train.size, (args.fm_batch,), device=ctx.device)
    batch = ctx.train.batch(index, hflip=bool(getattr(ctx.base_args, "hflip", False)))
    batch["sketch"] = drop_sketch(batch["sketch"], args.sketch_dropout)
    t = torch.rand(args.fm_batch, device=ctx.device)
    drop = torch.rand(args.fm_batch, device=ctx.device) < args.cfg_dropout
    return tsf.flow_matching_loss(model, batch, t, drop, ctx.use_bf16)


def sample_swap_batch(ctx: Context) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Movements × 2 target artists × 2 sketches of OTHER artists, + real paintings of each target."""
    art = ctx.art
    eligible = [style for style, classes in art.classes_of_style.items() if len(classes) >= 2]
    sketch_idx, target_cls, ref_idx = [], [], []
    for style in random.sample(eligible, min(ctx.args.movements, len(eligible))):
        for cls in random.sample(art.classes_of_style[style], 2):
            artist = int(art.artist_of_class[cls])
            for _ in range(2):
                i = random.randrange(ctx.train.size)
                while int(art.train_artist[i]) == artist:
                    i = random.randrange(ctx.train.size)
                sketch_idx.append(i)
                target_cls.append(cls)
            pool = art.indices_of_artist[artist]
            ref_idx += [int(pool[random.randrange(len(pool))]) for _ in range(ctx.args.refs_per_artist)]
    as_tensor = lambda values: torch.tensor(values, device=ctx.device)  # noqa: E731
    return as_tensor(sketch_idx), as_tensor(target_cls), as_tensor(ref_idx)


def rollout_endpoint(ctx: Context, model: torch.nn.Module, batch: Dict, tokens: torch.Tensor,
                     pooled: torch.Tensor) -> torch.Tensor:
    """Real ODE endpoint: no-grad Euler 0 → t_k (random, continuous), then --grad-steps
    differentiable steps t_k → 1 with gradient checkpointing (DRaFT-K)."""
    from torch.utils.checkpoint import checkpoint

    args, count, sketch = ctx.args, len(batch["z0"]), batch["sketch"]
    t_k = random.uniform(args.t_min, args.t_max)
    pre_steps = max(1, round(t_k * args.rollout_nfe))
    z = batch["z0"]
    with torch.no_grad(), ctx.autocast():
        for step in range(pre_steps):
            t = torch.full((count,), step * t_k / pre_steps, device=ctx.device)
            z = z + (t_k / pre_steps) * model(z, t, tokens, pooled, sketch).float()

    def one_step(z_in: torch.Tensor, t_value: float) -> torch.Tensor:
        with ctx.autocast():
            return model(z_in, torch.full((count,), t_value, device=ctx.device), tokens, pooled, sketch).float()

    dt, z = (1.0 - t_k) / args.grad_steps, z.detach()
    for step in range(args.grad_steps):
        z = z + dt * checkpoint(one_step, z, t_k + step * dt, use_reentrant=False)
    return z


def swapped_losses(ctx: Context, model: torch.nn.Module) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
    """Sketch of artist A + prompt of artist B → decoded endpoint → active losses (+ diagnostics)."""
    args, art = ctx.args, ctx.art
    sketch_idx, target_cls, ref_idx = sample_swap_batch(ctx)
    batch = ctx.train.batch(sketch_idx)
    batch["sketch"] = drop_sketch(batch["sketch"], args.sketch_dropout)
    artist = art.artist_of_class[target_cls]
    tokens, pooled = ctx.train.tokens[target_cls].float(), ctx.train.pooled[target_cls].float()
    with ctx.autocast():
        image = decode(ctx.frozen, rollout_endpoint(ctx, model, batch, tokens, pooled))
        e_out = clip_image_augmented(ctx.frozen, image, args.clip_crops)
    first_ref = ref_idx.view(-1, args.refs_per_artist)[:, 0].repeat_interleave(2)
    losses = {}
    if "anchor" in ctx.active:
        losses["anchor"] = loss_anchor(art, e_out, artist)
    if "proto" in ctx.active:
        losses["proto"] = loss_proto(art, e_out, artist, args.tau, args.name_logit_scale)
    if "supcon" in ctx.active:
        losses["supcon"] = loss_supcon(e_out, artist, ctx.train_e[ref_idx], art.train_artist[ref_idx], args.tau)
    if "dir_text" in ctx.active:
        losses["dir_text"] = loss_dir_text(art, e_out, ctx.train_e[sketch_idx], artist, art.train_artist[sketch_idx])
    if "clip_f" in ctx.active:
        losses["clip_f"] = loss_clip_f(e_out, ctx.train_e[first_ref])
    if "gram" in ctx.active or "content" in ctx.active:
        with ctx.autocast():
            features_out = vgg_features(ctx.frozen, image)
    if "gram" in ctx.active:
        with torch.no_grad(), ctx.autocast():
            # pixel banks live in CPU memory: index with CPU indices, then move the batch
            features_ref = vgg_features(ctx.frozen, uint8_to_m11(ctx.train_pix[first_ref.cpu()].to(ctx.device)))
        losses["gram"] = loss_gram(features_out, features_ref)
    if "content" in ctx.active:
        with torch.no_grad(), ctx.autocast():
            features_src = vgg_features(ctx.frozen, uint8_to_m11(ctx.train_pix[sketch_idx.cpu()].to(ctx.device)))
        losses["content"] = loss_content(features_out, features_src)
    with torch.no_grad():
        cos_a = (F.normalize(e_out - art.name_t[artist], dim=-1) * art.anchor_dir[artist]).sum(-1)
        diagnostics = {"swap_artist_acc": ((e_out @ art.centroid.T).argmax(1) == artist).float().mean().item(),
                       "swap_anchor_cos": cos_a.mean().item()}
    return losses, diagnostics


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation on sampled outputs (the selection criterion) and sample grids
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class EvalSet:
    """Fixed val sketches with two different swapped target classes each."""

    index: torch.Tensor
    target_a: torch.Tensor
    target_b: torch.Tensor
    grid_classes: List[int]


def make_eval_set(ctx: Context) -> EvalSet:
    """Deterministic choice of val sketches and swapped targets (same in every run)."""
    art, count = ctx.art, len(ctx.art.prompts)
    index = torch.randperm(ctx.val.size, generator=torch.Generator().manual_seed(1234))[:ctx.args.eval_sketches]
    rng = random.Random(99)

    def other_class(source_artist: int) -> int:
        return rng.choice([c for c in range(count) if int(art.artist_of_class[c]) != source_artist])

    sources = [int(art.val_artist[i]) for i in index.tolist()]
    target_a = torch.tensor([other_class(s) for s in sources], device=ctx.device)
    target_b = torch.tensor([other_class(s) for s in sources], device=ctx.device)
    grid = []
    for key in GRID_ARTIST_KEYS:
        hits = [c for c, p in enumerate(art.prompts) if key in p.lower().replace("é", "e")]
        if hits:
            grid.append(hits[0])
    return EvalSet(index.to(ctx.device), target_a, target_b, grid)


@torch.no_grad()
def generate(ctx: Context, model: torch.nn.Module, index: torch.Tensor, classes: torch.Tensor, seed: int,
             nfe: int = 25) -> torch.Tensor:
    """Decoded γ = 1 samples of val sketches `index` under prompts `classes`, in [-1, 1]."""
    batch = ctx.val.batch(index, generator=torch.Generator().manual_seed(seed))
    batch["tokens"], batch["pooled"] = ctx.val.tokens[classes].float(), ctx.val.pooled[classes].float()
    latents = tsf.sample_euler(model, batch, nfe, 1.0, ctx.use_bf16)
    with ctx.autocast():
        return decode(ctx.frozen, latents).float()


@torch.no_grad()
def evaluate(ctx: Context, model: torch.nn.Module, eval_set: EvalSet) -> Dict[str, float]:
    """Val flow-matching loss + Phase-0 quantities on sampled outputs with swapped prompts."""
    art = ctx.art
    val_args = argparse.Namespace(val_samples=ctx.args.val_samples, batch_size=32, no_text=False)
    results = {"val_fm": tsf.validation_loss(model, ctx.val, val_args, ctx.use_bf16)}
    embeddings, content = {}, []
    for tag, classes, seed in (("A1", eval_set.target_a, 0), ("A2", eval_set.target_a, 1), ("B1", eval_set.target_b, 0)):
        chunks = []
        for start in range(0, len(eval_set.index), 16):
            index = eval_set.index[start:start + 16]
            images = generate(ctx, model, index, classes[start:start + 16], seed)
            with ctx.autocast():
                chunks.append(clip_image(ctx.frozen, images).float())
                if tag == "A1":
                    out = vgg_features(ctx.frozen, images)["relu4_1"].float()
                    src = vgg_features(ctx.frozen, uint8_to_m11(ctx.val_pix[index.cpu()].to(ctx.device)))["relu4_1"]
                    content.append((out - src.float()).pow(2).mean(dim=(1, 2, 3)))
        embeddings[tag] = torch.cat(chunks)
    e, artist = embeddings["A1"], art.artist_of_class[eval_set.target_a]
    source = art.val_artist[eval_set.index]
    cos_a = (F.normalize(e - art.name_t[artist], dim=-1) * art.anchor_dir[artist]).sum(-1)
    prompt_effect = (embeddings["A1"] - embeddings["B1"]).norm(dim=-1).mean()
    seed_effect = (embeddings["A1"] - embeddings["A2"]).norm(dim=-1).mean()
    results.update({
        "artist_acc": ((e @ art.centroid.T).argmax(1) == artist).float().mean().item(),
        "name_acc": ((e @ art.name_t.T).argmax(1) == artist).float().mean().item(),
        "anchor_cos": cos_a.mean().item(),
        "anchor_gap": (art.target_cos[artist] - cos_a).mean().item(),
        "nearer_target": (((e - art.centroid[artist]) ** 2).sum(-1)
                          < ((e - art.centroid[source]) ** 2).sum(-1)).float().mean().item(),
        "prompt_seed_ratio": (prompt_effect / seed_effect.clamp(min=1e-8)).item(),
        "content_dist": torch.cat(content).mean().item(),
    })
    return results


def selection_score(results: Dict[str, float], base: Dict[str, float]) -> float:
    """Mean of artist acc, name acc and nearer-target rate; 0 if val FM is > 10 % worse than base."""
    if results["val_fm"] > 1.10 * base["val_fm"]:
        return 0.0
    return (results["artist_acc"] + results["name_acc"] + results["nearer_target"]) / 3


@torch.no_grad()
def save_grid(ctx: Context, model: torch.nn.Module, eval_set: EvalSet, step: int, out_dir: Path) -> None:
    """Rows: 4 val sketches. Columns: original painting, own prompt, then the grid artists."""
    from torchvision.utils import save_image

    index = eval_set.index[:4]
    resize = lambda images: F.interpolate(images, size=256, mode="bilinear", antialias=True)  # noqa: E731
    columns = [uint8_to_m11(ctx.val_pix[index.cpu()].to(ctx.device)),
               resize(generate(ctx, model, index, ctx.val.prompt_index[index], 0))]
    for cls in eval_set.grid_classes:
        columns.append(resize(generate(ctx, model, index, torch.full_like(index, cls), 0)))
    out_dir.mkdir(parents=True, exist_ok=True)
    grid = torch.stack(columns, 1).flatten(0, 1)
    save_image((grid + 1) / 2, out_dir / f"step_{step:07d}.png", nrow=len(columns))
    (out_dir / "columns.txt").write_text("original | own prompt | "
                                         + " | ".join(ctx.art.prompts[c] for c in eval_set.grid_classes))


# ─────────────────────────────────────────────────────────────────────────────
# Bookkeeping
# ─────────────────────────────────────────────────────────────────────────────
def append_row(path: Path, row: Dict) -> None:
    """Append-only CSV (header written once)."""
    new_file = not path.exists()
    with open(path, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row), extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def lr_at(step: int, args: argparse.Namespace) -> float:
    """Linear warm-up, then cosine decay to zero."""
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    progress = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.lr * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


def claim_run_folder(run_dir: Path, job_id: str) -> Path:
    """One job per run folder: refuse if another job refreshed the lock in the last 10 minutes."""
    lock = run_dir / "RUNNING"
    if lock.exists() and lock.read_text().strip() != job_id and time.time() - lock.stat().st_mtime < 600:
        raise SystemExit(f"{run_dir} is in use by job {lock.read_text().strip()}; use another --run-name")
    lock.write_text(job_id)
    return lock


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main(argv=None, frozen: Optional[Frozen] = None) -> None:
    """Fine-tune; `frozen` can be injected for tests."""
    args = parse_args(argv)
    start_time = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and not args.no_bf16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    budget_min = tsf.parse_slurm_time(args.time_left)

    run_dir = EXPERIMENT_DIR / args.run_name
    job_id = os.environ.get("SLURM_JOB_ID", f"local-{os.getpid()}")
    if args.eval_only:
        checkpoint_path = run_dir / "checkpoints" / args.eval_only
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"{checkpoint_path} not found")
    else:
        (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        lock = claim_run_folder(run_dir, job_id)

    # base run, data
    base_config = json.loads((EXPERIMENT_DIR / args.base_run / "config.json").read_text())
    base_args = argparse.Namespace(**{**base_config, "latent_dir": LATENT_DIR})
    clip_cache = torch.load(LATENT_DIR / "clip_text.pt", map_location="cpu", weights_only=False)
    train = tsf.LatentData(LATENT_DIR / "train.pt", clip_cache, base_args, device)
    val = tsf.LatentData(LATENT_DIR / "val.pt", clip_cache, base_args, device)
    prompts = list(clip_cache["prompts"])

    # frozen networks, banks, artist statistics
    frozen = frozen or load_frozen(device)
    train_pix, val_pix = build_pixel_bank("train", train.image_ids), build_pixel_bank("val", val.image_ids)
    train_e = clip_bank(frozen, train_pix, "train", device, use_bf16)
    val_e = clip_bank(frozen, val_pix, "val", device, use_bf16)
    art = build_artists(prompts, train, val, train_e, val_e, frozen, device)
    ctx = Context(args, base_args, device, use_bf16, train, val, frozen, art, train_e, val_e, train_pix, val_pix,
                  LOSS_SETS[args.loss_set])
    eval_set = make_eval_set(ctx)
    if args.eval_only:
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if "ema" not in state:
            raise KeyError(f"{checkpoint_path} has no 'ema' weights")
        config = state.get("config") or json.loads((run_dir / "config.json").read_text())
        model = tsf.SketchFlowDiT(sketch_channels=0 if train.sketch is None else train.sketch.shape[1],
                                  latent_size=train.target.shape[-1], patch=config["patch"], dim=config["hidden"],
                                  depth=config["depth"], heads=config["heads"]).to(device)
        model.load_state_dict(state["ema"])
        results = {"run": args.run_name, "checkpoint": args.eval_only, "step": state.get("step"),
                   **evaluate(ctx, model.eval(), eval_set)}
        out_path = run_dir / f"eval_{Path(args.eval_only).stem}.json"
        out_path.write_text(json.dumps(results, indent=2))
        print("EVAL-ONLY " + json.dumps(results), flush=True)
        print(f"Wrote {out_path}", flush=True)
        return
    import pandas as pd
    pd.DataFrame({"artist": art.names, "name_weight": art.name_weight.cpu().numpy(),
                  "target_cos": art.target_cos.cpu().numpy()}).to_csv(run_dir / "artist_anchor_stats.csv", index=False)

    # model: base EMA weights (or resume)
    model = tsf.SketchFlowDiT(sketch_channels=0 if train.sketch is None else train.sketch.shape[1],
                              latent_size=train.target.shape[-1], patch=base_args.patch, dim=base_args.hidden,
                              depth=base_args.depth, heads=base_args.heads).to(device)
    ema_model = deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)
    normaliser = LossNormaliser(args.norm_freeze)
    step, best_score = 0, -1.0
    last_path = run_dir / "checkpoints" / "last.pt"
    run_config = {**base_config, "run_name": args.run_name, "experiment_dir": str(EXPERIMENT_DIR),
                  "latent_dir": str(LATENT_DIR), "base_run": args.base_run, "base_checkpoint": args.base_checkpoint,
                  "finetune": {k: v for k, v in vars(args).items() if k != "time_left"},
                  "active_losses": list(ctx.active)}
    if last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"]); ema_model.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        normaliser.scale, step, best_score = state["loss_scale"], state["step"], state["best_score"]
        print(f"Resumed {args.run_name} at step {step:,} (best score {best_score:.3f})", flush=True)
    else:
        base_path = EXPERIMENT_DIR / args.base_run / "checkpoints" / args.base_checkpoint
        if not base_path.exists():
            raise FileNotFoundError(f"{base_path} not found")
        base_state = torch.load(base_path, map_location=device, weights_only=False)
        model.load_state_dict(base_state["ema"]); ema_model.load_state_dict(base_state["ema"])
        (run_dir / "config.json").write_text(json.dumps(run_config, indent=2, default=str))
        print(f"Initialised from {base_path} (step {base_state.get('step', '?')})", flush=True)

    def save_state(at_step: int) -> None:
        state = {"model": model.state_dict(), "ema": ema_model.state_dict(), "optimizer": optimizer.state_dict(),
                 "step": at_step, "loss_scale": normaliser.scale, "best_score": best_score, "config": run_config}
        tmp = last_path.with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(last_path)

    def save_ema(name: str, at_step: int) -> None:
        torch.save({"ema": ema_model.state_dict(), "step": at_step, "config": run_config},
                   run_dir / "checkpoints" / name)

    base_eval_path = run_dir / "base_eval.json"
    if base_eval_path.exists():
        base_eval = json.loads(base_eval_path.read_text())
    else:
        base_eval = evaluate(ctx, ema_model, eval_set)
        base_eval_path.write_text(json.dumps(base_eval, indent=2))
        append_row(run_dir / "metrics_eval.csv", {"step": 0, **base_eval, "score": float("nan"), "job_id": job_id})
        save_grid(ctx, ema_model, eval_set, 0, run_dir / "samples")
    print(f"Run {args.run_name}: losses {list(ctx.active)}, steps {args.steps:,}, lr {args.lr}, "
          f"base {args.base_run}/{args.base_checkpoint}, bf16 {use_bf16}, "
          f"time budget {f'{budget_min:.0f} min' if budget_min else 'none'}", flush=True)
    print("BASE " + " | ".join(f"{k} {v:.4f}" for k, v in base_eval.items()), flush=True)

    model.train()
    window_start, window_step, stop_reason = time.time(), step, "finished"
    while step < args.steps:
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, args)
        loss_fm = matched_loss(ctx, model)
        aux, diagnostics = swapped_losses(ctx, model)
        ramp = min(1.0, (step + 1) / args.aux_warmup)
        total = normaliser("fm", loss_fm, step) + ramp * sum(args.weights[k] * normaliser(k, v, step)
                                                              for k, v in aux.items())
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        step += 1
        tsf.update_ema(ema_model, model, min(args.ema, (1 + step) / (10 + step)))

        if step % args.log_every == 0 or step == 1:
            seconds = (time.time() - window_start) / max(step - window_step, 1)
            memory = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
            row = {"step": step, "lr": lr_at(step, args), "fm": loss_fm.item(), "total": total.item(),
                   "grad_norm": float(grad_norm), "s_per_it": seconds, "peak_mem_gb": memory,
                   **{k: v.item() for k, v in aux.items()}, **diagnostics, "job_id": job_id}
            append_row(run_dir / "metrics_train.csv", row)
            print(" | ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}"
                             for k, v in row.items() if k != "job_id"), flush=True)
            window_start, window_step = time.time(), step
            lock.touch()
        if step % args.eval_every == 0 or step == args.steps:
            results = evaluate(ctx, ema_model, eval_set)
            score = selection_score(results, base_eval)
            append_row(run_dir / "metrics_eval.csv", {"step": step, **results, "score": score, "job_id": job_id})
            print("  EVAL " + " | ".join(f"{k} {v:.4f}" for k, v in results.items()) + f" | score {score:.3f}",
                  flush=True)
            if score > best_score:
                best_score = score
                save_ema("ema_best.pt", step)
                print(f"  new best -> ema_best.pt (step {step:,}, score {score:.3f})", flush=True)
            model.train()
            lock.touch()
        if args.sample_every and (step % args.sample_every == 0 or step == args.steps):
            save_grid(ctx, ema_model, eval_set, step, run_dir / "samples")
            model.train()
        if step % args.ckpt_every == 0 or step == args.steps:
            save_state(step)
            if args.keep_ema_every and step % args.keep_ema_every == 0:
                save_ema(f"ema_{step:07d}.pt", step)
        if budget_min is not None and (time.time() - start_time) / 60 > budget_min - args.stop_margin_min:
            save_state(step)
            stop_reason = "time limit"
            break

    if step >= args.steps:
        save_ema("ema_final.pt", step)
    lock.unlink(missing_ok=True)
    print(f"Stopped at step {step:,} ({stop_reason}) after {(time.time() - start_time) / 60:.1f} min; "
          f"best score {best_score:.3f}. Run folder: {run_dir}", flush=True)
    if stop_reason == "time limit":
        print("Resubmit the same command to continue from checkpoints/last.pt.", flush=True)


if __name__ == "__main__":
    main()
