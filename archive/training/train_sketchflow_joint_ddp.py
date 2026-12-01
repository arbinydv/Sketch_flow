"""SketchFlow joint training: ONE run that teaches the velocity network (DiT) both to paint a sketch and to paint it in
the style of the artist named in the prompt. Nothing is fine-tuned: the network starts from random weights.
TxST is an external model used only for comparison and is never loaded here; only its loss ideas are used.

Schedule (one run, one cosine learning-rate schedule)
  steps 0 … --swap-start          own-artist pairs only (L_FM): the network first learns to paint
  --swap-start … + --aux-warmup   style-swap losses ramped in linearly
  afterwards                      both conditions in every batch until --steps

Every batch
  1. Own-artist pairs (--fm-batch): sketch of painting P + prompt of P's artist → flow matching L_FM towards P,
     with CFG dropout of the prompt. Case A at inference: same prompt → the original painting.
  2. Style swaps (--swap-artists × --sketches-per-artist): sketch of artist A + prompt of artist B. Case B at
     inference: A's scene as B would paint it. There is no target image, so the output is scored:
       a. no-gradient Euler z0 → z_tk, t_k ~ U[--t-min, --t-max]
       b. --grad-steps differentiable Euler steps t_k → 1 (gradient checkpointing): the real sampled latent
       c. frozen SD-VAE decoder → image → frozen CLIP ViT-L/14 and VGG-19
       d. losses (--losses):
            dir     directional CLIP: E_I(x̂) − E_I(painting A) ∥ E_T(prompt B) − E_T(prompt A)       (TxST)
            supcon  supervised contrastive, REAL paintings of B as the only positives                 (CLAST)
            con     content: VGG-19 relu4_1 of x̂ vs painting A; with --content-norm instance the per-channel
                    mean/std (A's colour and texture) are removed, so only the structure is kept      (TxST/AdaIN)
            style   mean and std of VGG-19 features (relu1_2 … relu4_1) of x̂ vs ONE real painting of B:
                    texture and colour statistics, which the CLIP losses do not see                   (TxST)
     Optional --swap-drop-basic p: zero the basic-sketch channels in a share p of the swaps (A's tone leak).

  L = L_FM + ramp · Σ_k λ_k · L_k   (each term divided by its typical magnitude, measured over the first
                                     --norm-freeze steps after --swap-start, then fixed)

Not used (lessons from D010, progress log 3 Nov 2026): no CLIP name/centroid cross-entropy, no anchor hinge, no
output-to-output contrastive positives, no checkpoint selection with CLIP (snapshots every --keep-ema-every steps;
choose with the deception rate and the image grids).

Optional --init checkpoint: start from an existing SketchFlow checkpoint (--config-run / --init-checkpoint) instead
of random weights, e.g. for a short check of the losses. The previous T1 recipe stays in finetune_txst_simple.py.

Inputs : experiments/<config-run>/config.json (architecture and data settings), data/wikiart_sketch/latents,
         data/wikiart_sketch/cache (pixel and CLIP banks shared with finetune_txst.py / evaluate_suite.py)
Outputs: experiments/<run-name>/ config.json, metrics_train.csv, metrics_eval.csv, samples/step_*.png,
         checkpoints/{last.pt, ema_<step>.pt, ema_final.pt}  (EMA files load with sketchflow.model.load_run)
         (with --init checkpoint also experiments/<config-run>/checkpoints/<init-checkpoint>)
Resumable: re-running with the same --run-name continues from checkpoints/last.pt.

Usage (Slurm): run_train_joint.sh in this folder; submit with 07_experiments/final_runs/submit_joint_training.sh.

MULTI-GPU VERSION (train_sketchflow_joint_ddp.py): identical recipe, data-parallel over the GPUs of one node.
  Start with  torchrun --standalone --nproc_per_node=<GPUs> train_sketchflow_joint_ddp.py <same arguments>
  (run_train_joint_ddp.sh). The TOTAL batch per step is the single-GPU batch: every GPU takes 1/<GPUs> of the
  own-artist pairs (--fm-batch) and of the sketches per target artist (--sketches-per-artist), with all
  --swap-artists target artists, so 16 + 24 images per step in total as before. After every backward pass the
  gradients are averaged over the GPUs (one all-reduce), so all GPUs apply the same update and stay identical.
  The loss normaliser sees the mean loss over all GPUs, so its scales are the same everywhere.
  Evaluation, sample grids, checkpoints and logs are written by GPU 0 only. With one GPU it behaves exactly
  like train_sketchflow_joint.py.
"""

import argparse
import datetime
import json
import os
import random
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finetune_txst as ftx  # noqa: E402  (frozen networks, pixel/CLIP banks, CLIP/VGG helpers: single source)

tsf = ftx.tsf                # model, data, flow-matching loss, sampler (train_sketchflow.py)
EXPERIMENT_DIR = ftx.EXPERIMENT_DIR
LATENT_DIR = ftx.LATENT_DIR
LOSS_NAMES = ("dir", "supcon", "con", "style")
GRID_ARTIST_KEYS = ("picasso", "cezanne", "monet", "aivazovsky")


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
def parse_args(argv=None) -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add = parser.add_argument
    add("--run-name", required=True, help="output folder under experiments/")
    add("--config-run", dest="base_run", default="s1_cos50k_flip",
        help="run whose config.json gives the architecture and data settings (patch, width, sketches, sigma, flip)")
    add("--init-checkpoint", dest="base_checkpoint", default="ema_0050000.pt",
        help="only with --init checkpoint: weights to start from, in experiments/<config-run>/checkpoints/")
    add("--losses", default="dir,supcon,con,style", help="subset of dir,supcon,con,style (ablation)")
    add("--weights", default="dir=1.0,supcon=1.0,con=1.0,style=1.0", help="loss weights after normalisation")
    add("--init", choices=["scratch", "checkpoint"], default="scratch",
        help="scratch: random weights (default); checkpoint: start from --config-run/--init-checkpoint")
    add("--swap-start", type=int, default=5_000, help="first step with style swaps (before: L_FM only)")
    add("--steps", type=int, default=50_000)
    add("--lr", type=float, default=1e-4)
    add("--warmup", type=int, default=1_000)
    add("--grad-clip", type=float, default=1.0)
    add("--ema", type=float, default=0.9999)
    add("--cfg-dropout", type=float, default=0.15)
    add("--fm-batch", type=int, default=16, help="own-artist pairs per step")
    add("--swap-artists", type=int, default=6, help="target artists per step (swaps = this × sketches-per-artist)")
    add("--sketches-per-artist", type=int, default=4, help="sketches of other artists per target artist")
    add("--refs-per-artist", type=int, default=4, help="real paintings per target artist (SupCon positives)")
    add("--negative-artists", type=int, default=8, help="extra artists whose real paintings are negatives")
    add("--t-min", type=float, default=0.3, help="t_k ~ U[t_min, t_max]")
    add("--t-max", type=float, default=0.8, help="t_k ~ U[t_min, t_max]")
    add("--grad-steps", type=int, default=3,
        help="differentiable Euler steps t_k -> 1 (1 = one-step estimate as in T1; 3 = real sampled image)")
    add("--swap-drop-basic", type=float, default=0.0,
        help="share of style swaps whose basic-sketch channels are zeroed (basic+detail conditioning only)")
    add("--rollout-nfe", type=int, default=8, help="no-grad Euler steps per unit time before t_k")
    add("--clip-crops", type=int, default=4, help="random crops for the CLIP image embedding (CLIPstyler)")
    add("--tau", type=float, default=0.07, help="SupCon temperature")
    add("--content-layers", default="relu4_1", help="VGG layers for L_con, e.g. relu4_1 or relu2_2,relu3_4")
    add("--style-layers", default="relu1_2,relu2_2,relu3_4,relu4_1",
        help="VGG layers for the style loss (TxST: relu1_2, relu2_2, relu3_4, relu4_1)")
    add("--content-norm", choices=["none", "instance"], default="instance",
        help="instance: normalise every VGG channel (zero mean, unit std over space) before L_con, so the "
             "loss compares structure only and no longer pulls towards the colour/texture statistics of A")
    add("--aux-warmup", type=int, default=5_000, help="linear ramp of the style-swap losses after --swap-start")
    add("--norm-freeze", type=int, default=200, help="loss scales are fixed after this many steps")
    add("--log-every", type=int, default=50)
    add("--eval-every", type=int, default=2_500)
    add("--eval-sketches", type=int, default=32)
    add("--val-samples", type=int, default=256)
    add("--sample-every", type=int, default=1_000)
    add("--ckpt-every", type=int, default=500)
    add("--keep-ema-every", type=int, default=5_000)
    add("--seed", type=int, default=0)
    add("--no-bf16", action="store_true")
    add("--time-left", default="", help="Slurm time left (squeue %%L); save and stop before it runs out")
    add("--stop-margin-min", type=float, default=15.0)
    add("--smoke", action="store_true", help="20-step test: plumbing, timing, memory")
    args = parser.parse_args(argv)
    args.losses = tuple(name.strip() for name in args.losses.split(",") if name.strip())
    unknown = set(args.losses) - set(LOSS_NAMES)
    if unknown:
        raise ValueError(f"unknown losses {unknown}; choose from {LOSS_NAMES}")
    args.weights = {name: float(value) for name, value in
                    (item.split("=") for item in args.weights.split(",") if item.strip())}
    args.content_layers = tuple(layer.strip() for layer in args.content_layers.split(","))
    args.style_layers = tuple(layer.strip() for layer in args.style_layers.split(","))
    if args.grad_steps < 1:
        raise ValueError("--grad-steps must be >= 1")
    if args.smoke:
        args.steps, args.log_every, args.eval_every, args.sample_every = 20, 5, 10, 20
        args.ckpt_every, args.keep_ema_every, args.aux_warmup, args.norm_freeze = 10, 0, 5, 5
        args.swap_start = min(args.swap_start, 5)
        args.eval_sketches, args.val_samples, args.warmup = 8, 16, 5
        args.stop_margin_min = min(args.stop_margin_min, 3.0)
    return args


# ─────────────────────────────────────────────────────────────────────────────
# Artists (from the training prompts "a painting by {artist}, {movement}")
# ─────────────────────────────────────────────────────────────────────────────
class ArtistIndex:
    """Artist of every prompt class and of every painting, and the paintings of every artist."""

    def __init__(self, prompts: List[str], train_prompt_index: torch.Tensor, val_prompt_index: torch.Tensor,
                 min_paintings: int):
        self.names = sorted({ftx.split_prompt(p)[0] for p in prompts})
        self.artist_of_class = torch.tensor([self.names.index(ftx.split_prompt(p)[0]) for p in prompts])
        self.train_artist = self.artist_of_class[train_prompt_index.cpu()]
        self.val_artist = self.artist_of_class[val_prompt_index.cpu()]
        self.classes_of_artist = [torch.where(self.artist_of_class == a)[0].tolist() for a in range(len(self.names))]
        self.paintings_of_artist = [torch.where(self.train_artist == a)[0] for a in range(len(self.names))]
        self.eligible = [a for a in range(len(self.names)) if len(self.paintings_of_artist[a]) >= min_paintings]


def sample_swap_batch(index: ArtistIndex, args: argparse.Namespace) -> Dict[str, torch.Tensor]:
    """Target artists × sketches of OTHER artists, the target prompt classes and the reference paintings."""
    targets = random.sample(index.eligible, args.swap_artists)
    sketch_idx, target_cls, target_artist, style_idx = [], [], [], []
    for artist in targets:
        for _ in range(args.sketches_per_artist):
            i = random.randrange(len(index.train_artist))
            while int(index.train_artist[i]) == artist:
                i = random.randrange(len(index.train_artist))
            sketch_idx.append(i)
            target_cls.append(random.choice(index.classes_of_artist[artist]))
            target_artist.append(artist)
            pool = index.paintings_of_artist[artist]
            style_idx.append(int(pool[random.randrange(len(pool))]))      # TxST: one style painting per output
    others = [a for a in index.eligible if a not in targets]
    reference_artists = targets + random.sample(others, min(args.negative_artists, len(others)))
    ref_idx, ref_artist = [], []
    for artist in reference_artists:
        pool = index.paintings_of_artist[artist]
        picks = pool[torch.randperm(len(pool))[:args.refs_per_artist]].tolist()
        ref_idx += picks
        ref_artist += [artist] * len(picks)
    as_tensor = torch.tensor
    return {"sketch_idx": as_tensor(sketch_idx), "target_cls": as_tensor(target_cls),
            "target_artist": as_tensor(target_artist), "ref_idx": as_tensor(ref_idx),
            "ref_artist": as_tensor(ref_artist), "style_idx": as_tensor(style_idx)}


# ─────────────────────────────────────────────────────────────────────────────
# Losses (TxST / CLAST)
# ─────────────────────────────────────────────────────────────────────────────
def loss_direction(e_out: torch.Tensor, e_source: torch.Tensor, text_target: torch.Tensor,
                   text_source: torch.Tensor) -> torch.Tensor:
    """TxST Eq. 4: 1 − cos(E_I(x̂) − E_I(painting A), E_T(prompt B) − E_T(prompt A))."""
    image_change = F.normalize(e_out - e_source, dim=-1)
    text_change = F.normalize(text_target - text_source, dim=-1)
    return (1 - (image_change * text_change).sum(-1)).mean()


def loss_supcon_real(e_out: torch.Tensor, artist_out: torch.Tensor, e_real: torch.Tensor,
                     artist_real: torch.Tensor, tau: float) -> torch.Tensor:
    """CLAST SupCon, output-vs-real term: positives = real paintings of the prompted artist,
    negatives = real paintings of the other artists in the batch."""
    log_prob = torch.log_softmax(e_out @ e_real.T / tau, dim=1)
    positives = (artist_out[:, None] == artist_real[None, :]).float()
    return -((log_prob * positives).sum(1) / positives.sum(1).clamp(min=1)).mean()


def loss_content(features_out: Dict[str, torch.Tensor], features_source: Dict[str, torch.Tensor],
                 layers: Tuple[str, ...], norm: str = "none") -> torch.Tensor:
    """Content loss: MSE of VGG-19 features to painting A (structure; relu4_1 as in AdaIN/TxST).
    With norm="instance" the per-channel mean and std (which carry A's style, as in AdaIN) are removed first."""
    def prepare(features: torch.Tensor) -> torch.Tensor:
        return F.instance_norm(features.float()) if norm == "instance" else features
    return sum(F.mse_loss(prepare(features_out[layer]), prepare(features_source[layer])) for layer in layers)


def mean_std(features: torch.Tensor, eps: float = 1e-5) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-channel mean and standard deviation over space, (B, C) each (TxST lib/losses.py calc_mean_std)."""
    flat = features.float().flatten(2)
    return flat.mean(-1), (flat.var(-1) + eps).sqrt()


def loss_style(features_out: Dict[str, torch.Tensor], features_style: Dict[str, torch.Tensor],
               layers: Tuple[str, ...]) -> torch.Tensor:
    """TxST/AdaIN style loss: MSE of per-channel mean and std of VGG-19 features, output vs real painting of B."""
    total = 0.0
    for layer in layers:
        mean_out, std_out = mean_std(features_out[layer])
        mean_ref, std_ref = mean_std(features_style[layer])
        total = total + F.mse_loss(mean_out, mean_ref) + F.mse_loss(std_out, std_ref)
    return total


# ─────────────────────────────────────────────────────────────────────────────
# The two branches
# ─────────────────────────────────────────────────────────────────────────────
class Trainer:
    """Data, frozen networks and both branches."""

    def __init__(self, args: argparse.Namespace, device: torch.device, use_bf16: bool):
        self.args, self.device, self.use_bf16 = args, device, use_bf16
        base_config = json.loads((EXPERIMENT_DIR / args.base_run / "config.json").read_text())
        self.base_config = base_config
        self.base_args = argparse.Namespace(**{**base_config, "latent_dir": LATENT_DIR})
        clip_cache = torch.load(LATENT_DIR / "clip_text.pt", map_location="cpu", weights_only=False)
        self.prompts = list(clip_cache["prompts"])
        self.train = tsf.LatentData(LATENT_DIR / "train.pt", clip_cache, self.base_args, device)
        self.val = tsf.LatentData(LATENT_DIR / "val.pt", clip_cache, self.base_args, device)
        self.frozen = ftx.load_frozen(device)
        self.train_pix = ftx.build_pixel_bank("train", self.train.image_ids)
        self.val_pix = ftx.build_pixel_bank("val", self.val.image_ids)
        self.train_e = ftx.clip_bank(self.frozen, self.train_pix, "train", device, use_bf16)
        self.val_e = ftx.clip_bank(self.frozen, self.val_pix, "val", device, use_bf16)
        with torch.no_grad():
            self.prompt_e = ftx.clip_text(self.frozen, self.prompts, device)        # projected, per class
        self.artists = ArtistIndex(self.prompts, self.train.prompt_index, self.val.prompt_index,
                                   args.refs_per_artist)

    def autocast(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16)

    def matched_loss(self, model: torch.nn.Module) -> torch.Tensor:
        """Own-artist prompt: plan §5 flow matching with the CFG null condition."""
        count = self.args.fm_batch
        index = torch.randint(0, self.train.size, (count,), device=self.device)
        batch = self.train.batch(index, hflip=bool(getattr(self.base_args, "hflip", False)))
        t = torch.rand(count, device=self.device)
        drop = torch.rand(count, device=self.device) < self.args.cfg_dropout
        return tsf.flow_matching_loss(model, batch, t, drop, self.use_bf16)

    def one_step_estimate(self, model: torch.nn.Module, batch: Dict, tokens: torch.Tensor,
                          pooled: torch.Tensor) -> torch.Tensor:
        """No-grad Euler z0 → z_tk, then --grad-steps differentiable Euler steps t_k → 1.
        K = 1: x̂1 = z_tk + (1 − t_k)·v_θ (one-step estimate). K > 1: gradient checkpointing per call (DRaFT-K)."""
        from torch.utils.checkpoint import checkpoint

        count, sketch = len(batch["z0"]), batch["sketch"]
        t_k = random.uniform(self.args.t_min, self.args.t_max)
        pre_steps = round(t_k * self.args.rollout_nfe)
        z = batch["z0"]
        if pre_steps > 0:
            dt = t_k / pre_steps
            with torch.no_grad(), self.autocast():
                for step in range(pre_steps):
                    t = torch.full((count,), step * dt, device=self.device)
                    z = z + dt * model(z, t, tokens, pooled, sketch).float()
        z = z.detach()

        def velocity_at(z_in: torch.Tensor, t_value: float) -> torch.Tensor:
            with self.autocast():
                return model(z_in, torch.full((count,), t_value, device=self.device), tokens, pooled, sketch).float()

        grad_steps = self.args.grad_steps
        dt = (1.0 - t_k) / grad_steps
        for step in range(grad_steps):
            t_value = t_k + step * dt
            velocity = velocity_at(z, t_value) if grad_steps == 1 else \
                checkpoint(velocity_at, z, t_value, use_reentrant=False)
            z = z + dt * velocity
        return z

    def swap_losses(self, model: torch.nn.Module) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
        """Style swap: sketch of A + prompt of B → one-step image → active losses (+ diagnostics)."""
        args, sel = self.args, sample_swap_batch(self.artists, self.args)
        sketch_idx = sel["sketch_idx"].to(self.device)
        target_cls = sel["target_cls"].to(self.device)
        batch = self.train.batch(sketch_idx)                                   # no full sketch dropout here
        if args.swap_drop_basic > 0 and batch["sketch"] is not None \
                and getattr(self.base_args, "sketch_cond", "basic+detail") == "basic+detail":
            basic_channels = batch["sketch"].shape[1] // 2                    # order: [basic, detail]
            drop = torch.rand(len(sketch_idx), device=self.device) < args.swap_drop_basic
            batch["sketch"] = batch["sketch"].clone()
            batch["sketch"][drop, :basic_channels] = 0.0
        tokens, pooled = self.train.tokens[target_cls].float(), self.train.pooled[target_cls].float()
        with self.autocast():
            image = ftx.decode(self.frozen, self.one_step_estimate(model, batch, tokens, pooled))
            e_out = ftx.clip_image_augmented(self.frozen, image, args.clip_crops)
        e_out = e_out.float()
        source_cls = self.train.prompt_index[sketch_idx]
        losses = {}
        if "dir" in args.losses:
            losses["dir"] = loss_direction(e_out, self.train_e[sketch_idx], self.prompt_e[target_cls],
                                           self.prompt_e[source_cls])
        if "supcon" in args.losses:
            losses["supcon"] = loss_supcon_real(e_out, sel["target_artist"].to(self.device),
                                                self.train_e[sel["ref_idx"].to(self.device)],
                                                sel["ref_artist"].to(self.device), args.tau)
        if "con" in args.losses or "style" in args.losses:
            with self.autocast():
                features_out = ftx.vgg_features(self.frozen, image)
        if "con" in args.losses:
            with torch.no_grad(), self.autocast():
                source_pix = ftx.uint8_to_m11(self.train_pix[sel["sketch_idx"]].to(self.device))
                features_source = ftx.vgg_features(self.frozen, source_pix)
            losses["con"] = loss_content(features_out, features_source, args.content_layers, args.content_norm)
        if "style" in args.losses:
            with torch.no_grad(), self.autocast():
                style_pix = ftx.uint8_to_m11(self.train_pix[sel["style_idx"]].to(self.device))
                features_style = ftx.vgg_features(self.frozen, style_pix)
            losses["style"] = loss_style(features_out, features_style, args.style_layers)
        with torch.no_grad():                    # logged only, never used for selection
            name_e = self.prompt_e
            hit = (e_out @ name_e.T).argmax(1)
            diagnostics = {"swap_prompt_top1": (self.artists.artist_of_class[hit.cpu()]
                                                == sel["target_artist"]).float().mean().item()}
        return losses, diagnostics

    # ── evaluation (logged, not used to pick checkpoints) ─────────────────────
    @torch.no_grad()
    def evaluate(self, model: torch.nn.Module) -> Dict[str, float]:
        """Val FM loss + style-swap recognition, content and same-prompt diversity on sampled outputs."""
        val_args = argparse.Namespace(val_samples=self.args.val_samples, batch_size=32, no_text=False)
        results = {"val_fm": tsf.validation_loss(model, self.val, val_args, self.use_bf16)}
        generator = torch.Generator().manual_seed(1234)
        index = torch.randperm(self.val.size, generator=generator)[:self.args.eval_sketches].to(self.device)
        source_artist = self.artists.val_artist[index.cpu()]
        rng = random.Random(99)
        target_cls = torch.tensor([rng.choice([c for c in range(len(self.prompts))
                                               if int(self.artists.artist_of_class[c]) != int(a)])
                                   for a in source_artist], device=self.device)
        embeddings = []
        for start in range(0, len(index), 16):
            sub = index[start:start + 16]
            batch = self.val.batch(sub, generator=torch.Generator().manual_seed(0))
            batch["tokens"] = self.val.tokens[target_cls[start:start + 16]].float()
            batch["pooled"] = self.val.pooled[target_cls[start:start + 16]].float()
            latents = tsf.sample_euler(model, batch, 25, 1.0, self.use_bf16)
            with self.autocast():
                embeddings.append(ftx.clip_image(self.frozen, ftx.decode(self.frozen, latents)).float())
        e = torch.cat(embeddings)
        target_artist = self.artists.artist_of_class[target_cls.cpu()]
        predicted = self.artists.artist_of_class[(e @ self.prompt_e.T).argmax(1).cpu()]
        same_prompt = [(e[torch.as_tensor(target_artist == a, device=self.device)]) for a in target_artist.unique()]
        pairwise = [float((g @ g.T).sum() - len(g)) / (len(g) * (len(g) - 1)) for g in same_prompt if len(g) > 1]
        results.update({
            "swap_prompt_top1": (predicted == target_artist).float().mean().item(),
            "swap_source_top1": (predicted == source_artist).float().mean().item(),
            "swap_content_cos": (e * self.val_e[index]).sum(-1).mean().item(),
            "swap_same_prompt_cos": float(np.mean(pairwise)) if pairwise else float("nan"),
        })
        model.train()
        return results

    @torch.no_grad()
    def save_grid(self, model: torch.nn.Module, step: int, out_dir: Path) -> None:
        """Rows: 4 val sketches. Columns: original painting, own prompt, then fixed artist prompts."""
        from torchvision.utils import save_image

        index = torch.arange(0, self.val.size, max(1, self.val.size // 4), device=self.device)[:4]
        grid_classes = [next(c for c, p in enumerate(self.prompts) if key in p.lower().replace("é", "e"))
                        for key in GRID_ARTIST_KEYS if any(key in p.lower().replace("é", "e") for p in self.prompts)]
        columns = [ftx.uint8_to_m11(self.val_pix[index.cpu()].to(self.device))]
        for classes in [self.val.prompt_index[index]] + [torch.full_like(index, c) for c in grid_classes]:
            batch = self.val.batch(index, generator=torch.Generator().manual_seed(0))
            batch["tokens"], batch["pooled"] = self.val.tokens[classes].float(), self.val.pooled[classes].float()
            with self.autocast():
                images = ftx.decode(self.frozen, tsf.sample_euler(model, batch, 25, 1.0, self.use_bf16)).float()
            columns.append(F.interpolate(images, size=256, mode="bilinear", antialias=True))
        out_dir.mkdir(parents=True, exist_ok=True)
        save_image((torch.stack(columns, 1).flatten(0, 1) + 1) / 2, out_dir / f"step_{step:07d}.png",
                   nrow=len(columns))
        (out_dir / "columns.txt").write_text("original | own prompt | "
                                             + " | ".join(self.prompts[c] for c in grid_classes))
        model.train()


# ─────────────────────────────────────────────────────────────────────────────
# Multi-GPU helpers (data parallel on one node; no-ops with a single process)
# ─────────────────────────────────────────────────────────────────────────────
def distributed_setup() -> Tuple[int, int, int]:
    """Rank, world size and local rank from torchrun; initialises NCCL when more than one process runs."""
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank, local_rank = int(os.environ.get("RANK", "0")), int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=90))   # evaluations run on GPU 0 only
    return rank, world, local_rank


def is_main() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


def barrier() -> None:
    if dist.is_initialized():
        dist.barrier()


def global_mean(value: torch.Tensor) -> torch.Tensor:
    """Forward value = mean of `value` over all GPUs (identical normaliser scales and logs everywhere);
    gradient = gradient of the local value (the averaging happens in average_gradients)."""
    if not dist.is_initialized():
        return value
    mean = value.detach().clone()
    dist.all_reduce(mean, op=dist.ReduceOp.SUM)
    mean /= dist.get_world_size()
    return value + (mean - value.detach())


def average_gradients(module: torch.nn.Module) -> None:
    """All-reduce (mean) of all gradients in one flat buffer."""
    if not dist.is_initialized():
        return
    grads = [p.grad for p in module.parameters() if p.grad is not None]
    flat = torch.cat([g.reshape(-1) for g in grads])
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    flat /= dist.get_world_size()
    offset = 0
    for g in grads:
        g.copy_(flat[offset:offset + g.numel()].view_as(g))
        offset += g.numel()


def broadcast_module(module: torch.nn.Module) -> None:
    """Copy all parameters and buffers of GPU 0 to the other GPUs (identical start)."""
    if dist.is_initialized():
        for tensor in module.state_dict().values():
            dist.broadcast(tensor, src=0)


class _NoLock:
    """Stand-in for the run-folder lock on GPUs other than 0."""

    def touch(self) -> None:
        pass

    def unlink(self, missing_ok: bool = True) -> None:
        pass


# ─────────────────────────────────────────────────────────────────────────────
# Main loop
# ─────────────────────────────────────────────────────────────────────────────
def main(argv=None) -> None:
    """Train SketchFlow in one run: flow matching from the start, style swaps from --swap-start."""
    args = parse_args(argv)
    start_time = time.time()
    rank, world, local_rank = distributed_setup()
    if world > 1:                                   # split the batch: same total images per step as on one GPU
        if args.fm_batch % world or args.sketches_per_artist % world:
            raise ValueError(f"--fm-batch {args.fm_batch} and --sketches-per-artist {args.sketches_per_artist} "
                             f"must be divisible by the number of GPUs ({world})")
        args.fm_batch //= world
        args.sketches_per_artist //= world
    if not is_main():
        sys.stdout = open(os.devnull, "w")          # one log: GPU 0 only
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and not args.no_bf16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)   # same init on every GPU
    budget_min = tsf.parse_slurm_time(args.time_left)

    run_dir = EXPERIMENT_DIR / args.run_name
    if is_main():
        (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        lock = ftx.claim_run_folder(run_dir, os.environ.get("SLURM_JOB_ID", f"local-{os.getpid()}"))
    else:
        lock = _NoLock()
    if not is_main():
        barrier()                                   # GPU 0 builds/caches the banks first, the others reuse them
    trainer = Trainer(args, device, use_bf16)
    if is_main():
        barrier()
    base = trainer.base_args

    model = tsf.SketchFlowDiT(sketch_channels=0 if trainer.train.sketch is None else trainer.train.sketch.shape[1],
                              latent_size=trainer.train.target.shape[-1], patch=base.patch, dim=base.hidden,
                              depth=base.depth, heads=base.heads).to(device)
    ema_model = deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)
    normaliser = ftx.LossNormaliser(args.norm_freeze)
    run_config = {**trainer.base_config, "run_name": args.run_name, "experiment_dir": str(EXPERIMENT_DIR),
                  "latent_dir": str(LATENT_DIR), "config_run": args.base_run, "init": args.init,
                  "init_checkpoint": args.base_checkpoint if args.init == "checkpoint" else None,
                  "training": {k: v for k, v in vars(args).items() if k != "time_left"},
                  "gpus": world, "batch_per_gpu": {"fm": args.fm_batch, "swaps": args.swap_artists * args.sketches_per_artist},
                  "method": ("SketchFlow single run: L_FM + style-swap losses " + "+".join(args.losses)
                             + f" from step {args.swap_start}, {args.grad_steps} grad step(s)")}
    step, last_path = 0, run_dir / "checkpoints" / "last.pt"
    if last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"]); ema_model.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        normaliser.scale, step = state["loss_scale"], state["step"]
        print(f"Resumed {args.run_name} at step {step:,}", flush=True)
    else:
        if args.init == "scratch":
            ema_model.load_state_dict(model.state_dict())
            print(f"Random initialisation (architecture and data settings of {args.base_run})", flush=True)
        else:
            base_path = EXPERIMENT_DIR / args.base_run / "checkpoints" / args.base_checkpoint
            base_state = torch.load(base_path, map_location=device, weights_only=False)
            model.load_state_dict(base_state["ema"]); ema_model.load_state_dict(base_state["ema"])
            print(f"Initialised from {base_path} (step {base_state.get('step', '?')})", flush=True)
        if is_main():
            (run_dir / "config.json").write_text(json.dumps(run_config, indent=2, default=str))
            base_eval = trainer.evaluate(ema_model)
            ftx.append_row(run_dir / "metrics_eval.csv", {"step": 0, **base_eval})
            print("STEP 0 " + " | ".join(f"{k} {v:.4f}" for k, v in base_eval.items()), flush=True)
            if args.sample_every:
                trainer.save_grid(ema_model, 0, run_dir / "samples")
    broadcast_module(model); broadcast_module(ema_model)          # identical weights on every GPU
    random.seed(args.seed + 1000 * rank); np.random.seed(args.seed + 1000 * rank)    # different data per GPU
    torch.manual_seed(args.seed + 1000 * rank)
    barrier()

    def save_state(at_step: int) -> None:
        if not is_main():
            return
        state = {"model": model.state_dict(), "ema": ema_model.state_dict(), "optimizer": optimizer.state_dict(),
                 "step": at_step, "loss_scale": normaliser.scale, "config": run_config}
        tmp = last_path.with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(last_path)

    def save_ema(name: str, at_step: int) -> None:
        if not is_main():
            return
        torch.save({"ema": ema_model.state_dict(), "step": at_step, "config": run_config},
                   run_dir / "checkpoints" / name)

    print(f"Run {args.run_name}: losses {args.losses}, weights {args.weights}, steps {args.steps:,}, "
          f"lr {args.lr}, init {args.init}, swaps from step {args.swap_start:,}, bf16 {use_bf16}", flush=True)
    model.train()
    window_start, window_step, stop_reason = time.time(), step, "finished"
    while step < args.steps:
        for group in optimizer.param_groups:
            group["lr"] = ftx.lr_at(step, args)
        loss_fm = global_mean(trainer.matched_loss(model))
        swap_step = step - args.swap_start                     # loss scales are measured from the swap start
        if swap_step >= 0:
            aux, diagnostics = trainer.swap_losses(model)
            aux = {k: global_mean(v) for k, v in aux.items()}
        else:                                                  # single run, painting phase: L_FM only
            aux, diagnostics = {}, {}
        ramp = min(1.0, (swap_step + 1) / args.aux_warmup) if swap_step >= 0 else 0.0
        total = normaliser("fm", loss_fm, swap_step) + ramp * sum(
            args.weights.get(k, 1.0) * normaliser(k, v, swap_step) for k, v in aux.items())
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        average_gradients(model)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        step += 1
        tsf.update_ema(ema_model, model, min(args.ema, (1 + step) / (10 + step)))

        if is_main() and (step % args.log_every == 0 or step == 1):
            seconds = (time.time() - window_start) / max(step - window_step, 1)
            memory = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
            row = {"step": step, "lr": ftx.lr_at(step, args), "fm": loss_fm.item(), "total": total.item(),
                   "grad_norm": float(grad_norm), "s_per_it": seconds, "peak_mem_gb": memory,
                   **{k: float("nan") for k in args.losses}, "swap_prompt_top1": float("nan"),   # fixed CSV columns
                   **{k: v.item() for k, v in aux.items()}, **diagnostics}
            ftx.append_row(run_dir / "metrics_train.csv", row)
            print(" | ".join(f"{k} {v:.4g}" for k, v in row.items()), flush=True)
            window_start, window_step = time.time(), step
            lock.touch()
        do_eval = step % args.eval_every == 0 or step == args.steps
        do_sample = bool(args.sample_every) and (step % args.sample_every == 0 or step == args.steps)
        if is_main() and do_eval:
            results = trainer.evaluate(ema_model)
            ftx.append_row(run_dir / "metrics_eval.csv", {"step": step, **results})
            print("  EVAL " + " | ".join(f"{k} {v:.4f}" for k, v in results.items()), flush=True)
            lock.touch()
        if is_main() and do_sample:
            trainer.save_grid(ema_model, step, run_dir / "samples")
        if step % args.ckpt_every == 0 or step == args.steps:
            save_state(step)
            if args.keep_ema_every and step % args.keep_ema_every == 0:
                save_ema(f"ema_{step:07d}.pt", step)
        if do_eval or do_sample or step % args.ckpt_every == 0:
            barrier()                               # the other GPUs wait while GPU 0 evaluates / saves
        out_of_time = torch.tensor(float(budget_min is not None and
                                         (time.time() - start_time) / 60 > budget_min - args.stop_margin_min),
                                   device=device)
        if dist.is_initialized():
            dist.broadcast(out_of_time, src=0)      # GPU 0 decides for all
        if bool(out_of_time.item()):
            save_state(step)
            stop_reason = "time limit"
            break

    if step >= args.steps:
        save_ema("ema_final.pt", step)
    lock.unlink(missing_ok=True)
    barrier()
    if dist.is_initialized():
        dist.destroy_process_group()
    print(f"Stopped at step {step:,} ({stop_reason}) after {(time.time() - start_time) / 60:.1f} min. "
          f"Run folder: {run_dir}", flush=True)
    if stop_reason == "time limit":
        print("Resubmit the same command to continue from checkpoints/last.pt.", flush=True)


if __name__ == "__main__":
    main()
