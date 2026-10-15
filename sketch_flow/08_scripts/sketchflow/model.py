"""Load a trained SketchFlow run and sample from it (model code lives in 04_training/train_sketchflow.py)."""
import sys
from typing import Dict, Optional, Tuple

import torch

from .paths import EXPERIMENT_DIR, TRAINING_CODE_DIR

if str(TRAINING_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_CODE_DIR))
from train_sketchflow import SketchFlowDiT, sample_euler  # noqa: E402  (single source of the model)

SKETCH_CHANNELS = {"basic+detail": ["basic", "detail"], "basic": ["basic"], "detail": ["detail"], "none": []}


def load_run(run_name: str, device: torch.device, checkpoint: str = "ema_0100000.pt") -> Tuple[torch.nn.Module, Dict]:
    """EMA weights of experiments/<run_name>/checkpoints/<checkpoint> (fallback: last.pt) + the run's settings."""
    folder = EXPERIMENT_DIR / run_name / "checkpoints"
    path = folder / checkpoint if (folder / checkpoint).exists() else folder / "last.pt"
    state = torch.load(path, map_location="cpu", weights_only=False)
    config = state["config"]
    channels = SKETCH_CHANNELS[config.get("sketch_cond", "basic+detail")]
    model = SketchFlowDiT(sketch_channels=4 * len(channels), latent_size=64, patch=config["patch"],
                          dim=config["hidden"], depth=config["depth"], heads=config["heads"])
    model.load_state_dict(state["ema"])
    info = {"run": run_name, "checkpoint": path.name, "step": state["step"], "source": config.get("source", "detail"),
            "channels": channels, "source_noise": float(config.get("source_noise", 0.0)),
            "no_text": bool(config.get("no_text", False))}
    return model.to(device).eval().requires_grad_(False), info


@torch.no_grad()
def sample(model: torch.nn.Module, info: Dict, latents: Dict[str, torch.Tensor], text: Dict[str, torch.Tensor],
           gamma: float = 1.0, nfe: int = 25, noise_seed: Optional[int] = 0) -> torch.Tensor:
    """Generate painting latents.

    latents: {"basic": (N,4,64,64), "detail": (N,4,64,64)} sketch latents of N inputs
    text:    {"tokens": (N,77,768), "pooled": (N,768)}, one prompt per input
    The start point is the run's source sketch + source_noise × N(0, I) with a seeded generator,
    so the same seed gives the same noise for every prompt.
    """
    device = next(model.parameters()).device
    source = latents[info["source"]].float()
    if info["source_noise"] > 0:
        generator = torch.Generator().manual_seed(int(noise_seed or 0))
        noise = torch.randn(source.shape[1:], generator=generator)            # one noise shared by all rows
        source = source + info["source_noise"] * noise
    sketch = torch.cat([latents[c].float() for c in info["channels"]], 1) if info["channels"] else None
    batch = {"z0": source.to(device), "sketch": None if sketch is None else sketch.to(device),
             "tokens": text["tokens"].to(device), "pooled": text["pooled"].to(device)}
    out = sample_euler(model, batch, nfe, gamma, device.type == "cuda", info["no_text"])
    model.eval()
    return out.float().cpu()
