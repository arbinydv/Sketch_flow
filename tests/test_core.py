"""Fast checks that need no data, no checkpoints and no downloads: `pytest -q` (runs on a laptop CPU)."""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "08_scripts"))
sys.path.insert(0, str(ROOT / "04_training"))

from sketchflow import paths  # noqa: E402
from sketchflow.encoders import make_prompt, split_prompt  # noqa: E402
from sketchflow.preprocess import centre_crop_resize, is_usable  # noqa: E402
from sketchflow.sketch import ink_ratio, preprocess_basic, preprocess_detail  # noqa: E402
from train_sketchflow import SketchFlowDiT, sample_euler  # noqa: E402


def test_paths_resolve():
    assert paths.TRAINING_CODE_DIR.name == "04_training"
    assert "local" in paths.describe() or "CSC" in paths.describe()


def test_prompt_round_trip():
    prompt = make_prompt("Claude Monet", "Impressionism")
    assert prompt == "a painting by Claude Monet, Impressionism"
    assert split_prompt(prompt) == ("Claude Monet", "Impressionism")


def test_crop_and_size_rules():
    wide = np.random.randint(0, 255, (300, 700, 3), dtype=np.uint8)
    assert centre_crop_resize(wide).size == (512, 512)
    assert not is_usable(np.zeros((100, 400, 3), dtype=np.uint8))      # short side < 256
    assert is_usable(np.zeros((300, 600, 3), dtype=np.uint8))


def test_anilines_inputs():
    rgb = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    assert preprocess_basic(rgb).shape == (3, 512, 512)
    assert preprocess_detail(rgb).shape == (2, 512, 512)
    assert ink_ratio(np.full((8, 8), 255, np.uint8)) == 0.0


def test_tiny_model_samples():
    model = SketchFlowDiT(sketch_channels=8, latent_size=16, patch=2, dim=64, depth=2, heads=2).eval()
    batch = {"z0": torch.randn(2, 4, 16, 16), "sketch": torch.randn(2, 8, 16, 16),
             "tokens": torch.randn(2, 77, 768), "pooled": torch.randn(2, 768)}
    out = sample_euler(model, batch, nfe=3, cfg_scale=3.0, use_bf16=False)
    assert out.shape == (2, 4, 16, 16) and torch.isfinite(out).all()
