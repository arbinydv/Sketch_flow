"""Stage 2 - SketchFlow training: latent flow matching from sketch to painting.

Research plan §4-6:
    z0 = VAE(detail sketch), z1 = VAE(painting), zt = (1 - t) z0 + t z1, t ~ U[0, 1]
    v_hat = DiT([zt | z_basic | z_detail], t, CLIP(prompt)),  loss = ||v_hat - (z1 - z0)||^2
    CFG: prompt replaced by a learned null embedding with p = 0.15
Defaults = plan §5: DiT-B/2 (depth 12, hidden 768, 12 heads, patch 2), AdamW (0.9, 0.999),
lr 1e-4 with cosine decay, batch 32, 100k steps, EMA 0.9999, bf16.
Additions (documented): 1k-step linear warm-up, gradient clipping at 1.0.
--source-noise sigma (E2): z0 = VAE(detail) + sigma * N(0, I). With sigma = 0 (main_b2) the
start point equals a reference channel, so the velocity is readable from the inputs and samples
regress to the conditional mean (muted colour, blur).

Inputs : $SKETCHFLOW_SCRATCH/data/wikiart_sketch/latents/{train,val}.pt, clip_text.pt
Outputs: $SKETCHFLOW_SCRATCH/experiments/<run_name>/
         config.json, metrics.csv, checkpoints/last.pt (+ ema_<step>.pt), samples/step_<step>.png

Resumable: re-running with the same --run-name continues from checkpoints/last.pt.

Usage (Slurm): see run_train.sh in this folder
    sbatch --partition=gputest --time=00:15:00 run_train.sh --run-name smoke --smoke
    sbatch run_train.sh --run-name main_b2
"""

import argparse
import csv
import json
import math
import os
import re
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRATCH_ROOT = Path(os.environ.get("SKETCHFLOW_SCRATCH", "/scratch/project_2009907/sketch_flow"))
LATENT_DIR = SCRATCH_ROOT / "data" / "wikiart_sketch" / "latents"
EXPERIMENT_DIR = SCRATCH_ROOT / "experiments"
VAE_ID = "stabilityai/sd-vae-ft-mse"
os.environ.setdefault("HF_HOME", str(SCRATCH_ROOT / "hf_cache"))


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
def parse_args(argv=None) -> argparse.Namespace:
    """Command-line options; defaults follow the research plan."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add = parser.add_argument
    add("--run-name", required=True, help="experiment folder name under experiments/")
    add("--latent-dir", type=Path, default=LATENT_DIR)
    add("--experiment-dir", type=Path, default=EXPERIMENT_DIR)
    # model (plan §4.3)
    add("--depth", type=int, default=12)
    add("--hidden", type=int, default=768)
    add("--heads", type=int, default=12)
    add("--patch", type=int, default=2)
    # conditioning / ablations (plan §8 + two-sketch decision)
    add("--source", choices=["detail", "basic"], default="detail", help="sketch used as flow source z0")
    add("--source-noise", type=float, default=0.0,
        help="sigma: source z0 = sketch latent + sigma * N(0, I). 0 = plain sketch source (main_b2)")
    add("--sketch-cond", choices=["basic+detail", "basic", "detail", "none"], default="basic+detail",
        help="sketch latents concatenated to the input as reference channels")
    add("--no-text", action="store_true", help="ablation: never use the CLIP prompt")
    add("--cfg-dropout", type=float, default=0.15)
    # optimisation (plan §5)
    add("--steps", type=int, default=100_000)
    add("--batch-size", type=int, default=32)
    add("--lr", type=float, default=1e-4)
    add("--warmup", type=int, default=1_000)
    add("--weight-decay", type=float, default=0.0)
    add("--grad-clip", type=float, default=1.0)
    add("--ema", type=float, default=0.9999)
    add("--no-bf16", action="store_true", help="train in fp32")
    add("--hflip", action="store_true", help="random horizontal flip of all latents (augmentation)")
    add("--compile", action="store_true", help="torch.compile the model (faster after warm-up)")
    add("--seed", type=int, default=0)
    # logging, validation, checkpoints
    add("--log-every", type=int, default=100)
    add("--val-every", type=int, default=2_000)
    add("--val-samples", type=int, default=512)
    add("--sample-every", type=int, default=10_000, help="0 disables sample grids")
    add("--sample-count", type=int, default=8)
    add("--ckpt-every", type=int, default=5_000)
    add("--keep-ema-every", type=int, default=25_000, help="also keep an EMA snapshot every N steps")
    add("--time-left", default="", help="Slurm time left (squeue %%L); stop and save before it runs out")
    add("--stop-margin-min", type=float, default=10.0)
    add("--smoke", action="store_true", help="300-step test run: timing, memory, checkpoint and samples")
    args = parser.parse_args(argv)
    if args.smoke:
        args.steps, args.log_every, args.val_every = 300, 50, 150
        args.sample_every, args.ckpt_every, args.keep_ema_every = 300, 150, 0
        args.val_samples = min(args.val_samples, 128)
        args.stop_margin_min = min(args.stop_margin_min, 2.0)   # gputest jobs have only 15 min
    return args


def parse_slurm_time(text: str) -> float | None:
    """Minutes from Slurm time formats: 'D-HH:MM:SS', 'HH:MM:SS', 'MM:SS'."""
    if not text or text.upper() in {"UNLIMITED", "NOT_SET", "INVALID"}:
        return None
    match = re.fullmatch(r"(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+)", text.strip())
    if not match:
        return None
    days, hours, minutes, seconds = (int(value) if value else 0 for value in match.groups())
    return days * 1440 + hours * 60 + minutes + seconds / 60


# ─────────────────────────────────────────────────────────────────────────────
# Model: DiT with AdaLN-Zero (time + pooled text) and cross-attention to CLIP tokens
# (same architecture as the Colab smoke test, plan §4.3)
# ─────────────────────────────────────────────────────────────────────────────
def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10_000) -> torch.Tensor:
    """Sinusoidal embedding of t in [0, 1] (scaled by 1000 as in DiT)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device) / half)
    args = 1000.0 * t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def sincos_pos_embed_2d(dim: int, grid_size: int) -> torch.Tensor:
    """Fixed 2-D sine-cosine position embedding, shape (grid², dim)."""
    def one_axis(axis_dim: int, positions: torch.Tensor) -> torch.Tensor:
        omega = 1.0 / 10_000 ** (torch.arange(axis_dim // 2, dtype=torch.float32) / (axis_dim / 2))
        angles = positions.flatten()[:, None] * omega[None]
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)

    coords = torch.arange(grid_size, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(coords, coords, indexing="ij")
    return torch.cat([one_axis(dim // 2, grid_y), one_axis(dim // 2, grid_x)], dim=1)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """AdaLN modulation."""
    return x * (1 + scale[:, None]) + shift[:, None]


class Attention(nn.Module):
    """Multi-head self- or cross-attention using PyTorch SDPA (flash attention on GPU)."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.to_q = nn.Linear(dim, dim)
        self.to_kv = nn.Linear(dim, 2 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        context = x if context is None else context
        batch, tokens, dim = x.shape
        head_dim = dim // self.heads
        query = self.to_q(x).view(batch, tokens, self.heads, head_dim).transpose(1, 2)
        key, value = (self.to_kv(context).view(batch, context.shape[1], 2, self.heads, head_dim)
                      .permute(2, 0, 3, 1, 4))
        out = F.scaled_dot_product_attention(query, key, value)
        return self.proj(out.transpose(1, 2).reshape(batch, tokens, dim))


class DiTBlock(nn.Module):
    """Self-attention + cross-attention + MLP; AdaLN-Zero on attention and MLP."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.norm_self = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.self_attention = Attention(dim, heads)
        self.norm_cross = nn.LayerNorm(dim, eps=1e-6)
        self.cross_attention = Attention(dim, heads)
        self.norm_mlp = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(approximate="tanh"),
                                 nn.Linear(4 * dim, dim))
        self.ada_ln = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))

    def forward(self, x: torch.Tensor, cond: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.ada_ln(cond).chunk(6, dim=-1)
        x = x + gate_a[:, None] * self.self_attention(modulate(self.norm_self(x), shift_a, scale_a))
        x = x + self.cross_attention(self.norm_cross(x), context)
        x = x + gate_m[:, None] * self.mlp(modulate(self.norm_mlp(x), shift_m, scale_m))
        return x


class FinalLayer(nn.Module):
    """AdaLN + linear projection back to patch values."""

    def __init__(self, dim: int, patch: int, out_channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ada_ln = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.linear = nn.Linear(dim, patch * patch * out_channels)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift, scale = self.ada_ln(cond).chunk(2, dim=-1)
        return self.linear(modulate(self.norm(x), shift, scale))


class SketchFlowDiT(nn.Module):
    """Velocity network v_theta(z_t, t, c [, sketch latents]) for latent flow matching."""

    def __init__(self, latent_channels: int = 4, sketch_channels: int = 8, latent_size: int = 64,
                 patch: int = 2, dim: int = 768, depth: int = 12, heads: int = 12,
                 text_dim: int = 768, text_tokens: int = 77):
        super().__init__()
        self.latent_channels, self.patch = latent_channels, patch
        self.patch_embed = nn.Conv2d(latent_channels + sketch_channels, dim, patch, patch)
        self.register_buffer("pos_embed", sincos_pos_embed_2d(dim, latent_size // patch)[None],
                             persistent=False)
        self.time_mlp = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.pooled_mlp = nn.Sequential(nn.Linear(text_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.context_proj = nn.Linear(text_dim, dim)
        self.null_tokens = nn.Parameter(torch.randn(1, text_tokens, text_dim) * 0.02)   # CFG null
        self.null_pooled = nn.Parameter(torch.randn(1, text_dim) * 0.02)
        self.blocks = nn.ModuleList(DiTBlock(dim, heads) for _ in range(depth))
        self.final = FinalLayer(dim, patch, latent_channels)
        self._init_weights()

    def _init_weights(self) -> None:
        """Xavier init; AdaLN-Zero gates and the output layer start at zero."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        weight = self.patch_embed.weight
        nn.init.xavier_uniform_(weight.view(weight.shape[0], -1))
        nn.init.zeros_(self.patch_embed.bias)
        for block in self.blocks:
            nn.init.zeros_(block.ada_ln[-1].weight); nn.init.zeros_(block.ada_ln[-1].bias)
        for layer in (self.final.ada_ln[-1], self.final.linear):
            nn.init.zeros_(layer.weight); nn.init.zeros_(layer.bias)

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        """(B, N, p·p·C) → (B, C, H, W)."""
        batch, tokens, _ = x.shape
        side, patch, channels = int(tokens ** 0.5), self.patch, self.latent_channels
        x = x.view(batch, side, side, patch, patch, channels).permute(0, 5, 1, 3, 2, 4)
        return x.reshape(batch, channels, side * patch, side * patch)

    def forward(self, z_t: torch.Tensor, t: torch.Tensor, text_tokens: torch.Tensor,
                text_pooled: torch.Tensor, sketch_latents: torch.Tensor | None = None,
                drop_text: torch.Tensor | None = None) -> torch.Tensor:
        """Predict the velocity; ``drop_text`` (bool, B) swaps in the learned null condition."""
        if drop_text is not None:
            text_tokens = torch.where(drop_text[:, None, None],
                                      self.null_tokens.to(text_tokens.dtype), text_tokens)
            text_pooled = torch.where(drop_text[:, None],
                                      self.null_pooled.to(text_pooled.dtype), text_pooled)
        x = z_t if sketch_latents is None else torch.cat([z_t, sketch_latents], dim=1)
        x = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed
        cond = self.time_mlp(timestep_embedding(t, 256)) + self.pooled_mlp(text_pooled)
        context = self.context_proj(text_tokens)
        for block in self.blocks:
            x = block(x, cond, context)
        return self.unpatchify(self.final(x, cond))


# ─────────────────────────────────────────────────────────────────────────────
# Data (everything fits in GPU memory: train ≈ 0.8 GB of fp16 latents)
# ─────────────────────────────────────────────────────────────────────────────
class LatentData:
    """One split's cached latents + prompt embeddings, kept on the GPU."""

    def __init__(self, path: Path, clip_text: dict, args: argparse.Namespace, device: torch.device):
        data = torch.load(path, map_location="cpu", weights_only=False)
        self.image_ids = data["image_ids"]
        self.size = len(self.image_ids)
        self.source = data[args.source].to(device)
        self.target = data["painting"].to(device)
        channels = {"basic+detail": ["basic", "detail"], "basic": ["basic"],
                    "detail": ["detail"], "none": []}[args.sketch_cond]
        self.sketch = torch.cat([data[name] for name in channels], 1).to(device) if channels else None
        self.prompt_index = data["prompt_index"].to(device)
        self.tokens = clip_text["tokens"].to(device)
        self.pooled = clip_text["pooled"].to(device)
        self.source_noise = args.source_noise

    def batch(self, index: torch.Tensor, hflip: bool = False,
              generator: torch.Generator | None = None) -> dict:
        """Gather a batch (fp32) by sample index.

        With --source-noise sigma > 0, the flow starts from sketch + sigma * noise, so the
        start point no longer reveals the target velocity (fixes the z0 = reference shortcut).
        ``generator`` (CPU) makes that noise repeatable for validation and sample grids.
        """
        z0, z1 = self.source[index].float(), self.target[index].float()
        clean_source = z0
        if self.source_noise > 0:
            noise = torch.randn(z0.shape, generator=generator).to(z0.device) if generator is not None \
                else torch.randn_like(z0)
            z0 = z0 + self.source_noise * noise
        sketch = None if self.sketch is None else self.sketch[index].float()
        if hflip:
            flip = torch.rand(len(index), device=index.device) < 0.5
            flip_fn = lambda x: torch.where(flip[:, None, None, None], x.flip(-1), x)
            z0, z1, clean_source = flip_fn(z0), flip_fn(z1), flip_fn(clean_source)
            sketch = None if sketch is None else flip_fn(sketch)
        prompts = self.prompt_index[index]
        return {"z0": z0, "z1": z1, "sketch": sketch, "source_clean": clean_source,
                "tokens": self.tokens[prompts].float(), "pooled": self.pooled[prompts].float()}


# ─────────────────────────────────────────────────────────────────────────────
# Training utilities
# ─────────────────────────────────────────────────────────────────────────────
def flow_matching_loss(model: nn.Module, batch: dict, t: torch.Tensor, drop: torch.Tensor,
                       use_bf16: bool) -> torch.Tensor:
    """MSE between predicted and true velocity z1 - z0 at z_t = (1 - t) z0 + t z1."""
    z0, z1 = batch["z0"], batch["z1"]
    t_ = t[:, None, None, None]
    z_t = (1 - t_) * z0 + t_ * z1
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        velocity = model(z_t, t, batch["tokens"], batch["pooled"], batch["sketch"], drop)
    return F.mse_loss(velocity.float(), z1 - z0)


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    """EMA of all parameters."""
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.lerp_(param.detach(), 1 - decay)


def lr_at(step: int, args: argparse.Namespace) -> float:
    """Linear warm-up, then cosine decay to 0 (plan: 1e-4, cosine)."""
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    progress = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.lr * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


@torch.no_grad()
def validation_loss(model: nn.Module, data: LatentData, args: argparse.Namespace,
                    use_bf16: bool) -> float:
    """Loss on a fixed val subset with fixed t (comparable across steps), text kept."""
    model.eval()
    generator = torch.Generator(device="cpu").manual_seed(1234)
    count = min(args.val_samples, data.size)
    indices = torch.randperm(data.size, generator=generator)[:count].to(data.target.device)
    times = torch.rand(count, generator=generator).to(data.target.device)
    total = 0.0
    for start in range(0, count, args.batch_size):
        index = indices[start:start + args.batch_size]
        batch = data.batch(index, generator=generator)   # fixed source noise too
        drop = torch.zeros(len(index), dtype=torch.bool, device=index.device)
        if args.no_text:
            drop[:] = True
        total += flow_matching_loss(model, batch, times[start:start + len(index)], drop,
                                    use_bf16).item() * len(index)
    model.train()
    return total / count


@torch.no_grad()
def sample_euler(model: nn.Module, batch: dict, nfe: int, cfg_scale: float, use_bf16: bool,
                 no_text: bool = False) -> torch.Tensor:
    """Integrate dz/dt = v from t = 0 (sketch) to t = 1 (painting) with Euler steps and CFG."""
    model.eval()
    z, sketch = batch["z0"].clone(), batch["sketch"]
    count, dt = len(z), 1.0 / nfe
    for step in range(nfe):
        t = torch.full((count,), step * dt, device=z.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            if no_text:
                drop = torch.ones(count, dtype=torch.bool, device=z.device)
                velocity = model(z, t, batch["tokens"], batch["pooled"], sketch, drop)
            elif cfg_scale == 1.0:
                velocity = model(z, t, batch["tokens"], batch["pooled"], sketch)
            else:
                double = lambda x: None if x is None else torch.cat([x, x])
                drop = torch.cat([torch.zeros(count, dtype=torch.bool, device=z.device),
                                  torch.ones(count, dtype=torch.bool, device=z.device)])
                v_cond, v_uncond = model(double(z), torch.cat([t, t]), double(batch["tokens"]),
                                         double(batch["pooled"]), double(sketch), drop).chunk(2)
                velocity = v_uncond + cfg_scale * (v_cond - v_uncond)
        z = z + dt * velocity.float()
    model.train()
    return z


def load_vae(device: torch.device):
    """Frozen SD-VAE for decoding sample grids (None if unavailable)."""
    try:
        from diffusers import AutoencoderKL
        return AutoencoderKL.from_pretrained(VAE_ID).to(device).eval().requires_grad_(False)
    except Exception as error:  # samples are optional; training continues
        print(f"[warn] VAE not available, sample grids disabled: {error}", flush=True)
        return None


@torch.no_grad()
def save_sample_grid(ema_model: nn.Module, vae, data: LatentData, step: int, out_dir: Path,
                     args: argparse.Namespace, use_bf16: bool) -> None:
    """Fixed val sketches → generated paintings (γ = 1 and γ = 3, 25 NFE), saved as one PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    count = min(args.sample_count, data.size)
    index = torch.linspace(0, data.size - 1, count).long().to(data.target.device)  # fixed picks
    batch = data.batch(index, generator=torch.Generator(device="cpu").manual_seed(4321))
    columns = {"source sketch": batch["source_clean"], "target": batch["z1"],
               "γ=1 · 25 NFE": sample_euler(ema_model, batch, 25, 1.0, use_bf16, args.no_text)}
    if not args.no_text:
        columns["γ=3 · 25 NFE"] = sample_euler(ema_model, batch, 25, 3.0, use_bf16)
    decoded = {name: (vae.decode(latents / 0.18215).sample.clamp(-1, 1) + 1) / 2
               for name, latents in columns.items()}
    fig, axes = plt.subplots(count, len(decoded), figsize=(2.4 * len(decoded), 2.4 * count), squeeze=False)
    for col, (name, images) in enumerate(decoded.items()):
        for row in range(count):
            axes[row, col].imshow(images[row].permute(1, 2, 0).float().cpu().numpy())
            axes[row, col].set_xticks([]); axes[row, col].set_yticks([])
            if row == 0:
                axes[row, col].set_title(name, fontsize=9)
    fig.suptitle(f"{args.run_name} · step {step:,} · EMA", fontsize=10)
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"step_{step:07d}.png", dpi=80)
    plt.close(fig)


def save_checkpoint(path: Path, model, ema_model, optimizer, step: int, args) -> None:
    """Atomic save of everything needed to resume."""
    state = {"model": model.state_dict(), "ema": ema_model.state_dict(),
             "optimizer": optimizer.state_dict(), "step": step, "config": vars(args) | {
                 "latent_dir": str(args.latent_dir), "experiment_dir": str(args.experiment_dir)},
             "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()
             if torch.cuda.is_available() else None}
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


# ─────────────────────────────────────────────────────────────────────────────
# Main loop
# ─────────────────────────────────────────────────────────────────────────────
def main(argv=None) -> None:
    args = parse_args(argv)
    start_time = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and not args.no_bf16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    run_dir = args.experiment_dir / args.run_name
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    budget_min = parse_slurm_time(args.time_left)

    clip_text = torch.load(args.latent_dir / "clip_text.pt", map_location="cpu", weights_only=False)
    train = LatentData(args.latent_dir / "train.pt", clip_text, args, device)
    val = LatentData(args.latent_dir / "val.pt", clip_text, args, device)
    sketch_channels = 0 if train.sketch is None else train.sketch.shape[1]

    model = SketchFlowDiT(sketch_channels=sketch_channels, latent_size=train.target.shape[-1],
                          patch=args.patch, dim=args.hidden, depth=args.depth, heads=args.heads).to(device)
    ema_model = deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999),
                                  weight_decay=args.weight_decay)
    n_params = sum(p.numel() for p in model.parameters())

    step = 0
    last_path = run_dir / "checkpoints" / "last.pt"
    if last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"]); ema_model.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"]); step = state["step"]
        torch.set_rng_state(state["torch_rng"].cpu())        # RNG states must be CPU ByteTensors
        if state.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([rng.cpu() for rng in state["cuda_rng"]])
        print(f"Resumed from {last_path} at step {step:,}", flush=True)
    else:
        (run_dir / "config.json").write_text(json.dumps(
            vars(args) | {"latent_dir": str(args.latent_dir), "experiment_dir": str(args.experiment_dir),
                          "n_params": n_params, "train_size": train.size, "val_size": val.size},
            indent=2, default=str))

    forward_model = torch.compile(model) if args.compile else model
    vae = load_vae(device) if args.sample_every else None
    metrics_path = run_dir / "metrics.csv"
    new_metrics = not metrics_path.exists()
    metrics_file = open(metrics_path, "a", newline="")
    writer = csv.writer(metrics_file)
    if new_metrics:
        writer.writerow(["step", "train_loss", "val_loss", "val_loss_ema", "lr", "steps_per_s",
                         "elapsed_min"])

    print(f"Run {args.run_name}: {n_params / 1e6:.1f} M params, train {train.size:,}, val {val.size:,}, "
          f"sketch channels {sketch_channels}, source {args.source}, text {'off' if args.no_text else 'on'}, "
          f"bf16 {use_bf16}, device {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}, "
          f"time budget {f'{budget_min:.0f} min' if budget_min else 'none'}", flush=True)

    model.train()
    running_loss, running_count, window_start, window_step = 0.0, 0, time.time(), step
    stop_reason = "finished"
    while step < args.steps:
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, args)
        index = torch.randint(0, train.size, (args.batch_size,), device=device)
        batch = train.batch(index, hflip=args.hflip)
        t = torch.rand(args.batch_size, device=device)                       # plan: uniform t
        drop = torch.rand(args.batch_size, device=device) < args.cfg_dropout
        if args.no_text:
            drop = torch.ones_like(drop)
        loss = flow_matching_loss(forward_model, batch, t, drop, use_bf16)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        step += 1
        update_ema(ema_model, model, min(args.ema, (1 + step) / (10 + step)))   # EMA warm-up
        running_loss += loss.item(); running_count += 1

        if step % args.log_every == 0 or step == args.steps:
            rate = (step - window_step) / max(time.time() - window_start, 1e-9)
            eta_h = (args.steps - step) / max(rate, 1e-9) / 3600
            memory = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
            print(f"step {step:>7,} | loss {running_loss / running_count:.4f} | lr {lr_at(step, args):.2e} | "
                  f"{rate:5.2f} it/s | ETA {eta_h:5.2f} h | peak mem {memory:.1f} GB", flush=True)
            writer.writerow([step, running_loss / running_count, "", "", lr_at(step, args), rate,
                             (time.time() - start_time) / 60])
            metrics_file.flush()
            running_loss, running_count, window_start, window_step = 0.0, 0, time.time(), step

        if step % args.val_every == 0 or step == args.steps:
            val_loss = validation_loss(model, val, args, use_bf16)
            val_loss_ema = validation_loss(ema_model, val, args, use_bf16)
            print(f"  val loss {val_loss:.4f} | EMA {val_loss_ema:.4f}", flush=True)
            writer.writerow([step, "", val_loss, val_loss_ema, "", "", (time.time() - start_time) / 60])
            metrics_file.flush()

        if vae is not None and (step % args.sample_every == 0 or step == args.steps):
            save_sample_grid(ema_model, vae, val, step, run_dir / "samples", args, use_bf16)

        if step % args.ckpt_every == 0 or step == args.steps:
            save_checkpoint(last_path, model, ema_model, optimizer, step, args)
            if args.keep_ema_every and step % args.keep_ema_every == 0:
                torch.save({"ema": ema_model.state_dict(), "step": step, "config": vars(args)},
                           run_dir / "checkpoints" / f"ema_{step:07d}.pt")

        if budget_min is not None and (time.time() - start_time) / 60 > budget_min - args.stop_margin_min:
            save_checkpoint(last_path, model, ema_model, optimizer, step, args)
            stop_reason = "time limit"
            break

    metrics_file.close()
    print(f"Stopped at step {step:,} ({stop_reason}) after {(time.time() - start_time) / 60:.1f} min. "
          f"Run folder: {run_dir}", flush=True)
    if stop_reason == "time limit":
        print("Resubmit the same command to continue from checkpoints/last.pt.", flush=True)


if __name__ == "__main__":
    main()
