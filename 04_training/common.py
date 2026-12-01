"""Shared parts of Stage 2 training and of the evaluation suite.

Paths, the frozen networks (SD-VAE decoder, CLIP ViT-L/14, VGG-19), the banks of real paintings and their
CLIP embeddings, image helpers (decode, CLIP and VGG features, Gram matrices) and small training utilities
(learning-rate schedule, loss normalisation, CSV logging, run folders).

Used by train_stage2.py and 06_evaluation/evaluate_suite.py. Extracted from the earlier fine-tuning script
(archive/training/finetune_txst.py), which also contained loss variants that the final model does not use.
"""

import argparse
import csv
import math
import os
import random
import sys
import time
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
import train_stage1 as tsf  # noqa: E402  (model, data, sampler: single source)
CLIP_ID = "openai/clip-vit-large-patch14"
VAE_SCALE = 0.18215
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
VGG_LAYERS = {3: "relu1_2", 8: "relu2_2", 17: "relu3_4", 20: "relu4_1"}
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
def gram(feature: torch.Tensor) -> torch.Tensor:
    """Normalised Gram matrix (B, C, C)."""
    batch, channels, height, width = feature.shape
    flat = feature.reshape(batch, channels, height * width)
    return flat @ flat.transpose(1, 2) / (channels * height * width)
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
