"""AniLines basic + detail sketch extraction, identical to the WikiArt extraction notebook
(01_sketch_extraction/aniLines_sketch/03_anilines_full_extraction.ipynb) and AniLines' infer.py."""
import sys
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance

from .paths import ANILINES_DIR

MODES = ("basic", "detail")
INPUT_CHANNELS = {"basic": 3, "detail": 2}
SHARPNESS_FACTOR = 6.0      # infer.py: increase_sharpness(img, factor=6.0)
INK_THRESHOLD = 128         # a sketch pixel < 128 counts as ink
MIN_DETAIL_INK = 0.003      # WikiArt QC rule: detail sketches below this are near-blank


def preprocess_basic(rgb: np.ndarray) -> np.ndarray:
    """Basic mode input: RGB after PIL sharpness ×6 → (3, H, W) uint8."""
    sharpened = ImageEnhance.Sharpness(Image.fromarray(rgb)).enhance(SHARPNESS_FACTOR)
    return np.asarray(sharpened).transpose(2, 0, 1).copy()


def preprocess_detail(rgb: np.ndarray) -> np.ndarray:
    """Detail mode input: gray + inverted min-max Sobel magnitude → (2, H, W) uint8."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    magnitude = cv2.magnitude(cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3))
    sobel = 255 - cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8UC1)
    return np.stack([gray, sobel])


def ink_ratio(sketch: np.ndarray) -> float:
    """Share of dark pixels (< 128) in a uint8 sketch."""
    return float((np.asarray(sketch) < INK_THRESHOLD).mean())


class SketchExtractor:
    """Both frozen AniLines U-Nets. ``extractor(list_of_rgb_uint8)`` → {"basic": [...], "detail": [...]}."""

    def __init__(self, device: torch.device, anilines_dir: Path = ANILINES_DIR, fp16: bool = True,
                 batch_size: int = 16):
        if str(anilines_dir) not in sys.path:
            sys.path.insert(0, str(anilines_dir))
        from network.line_extractor import LineExtractor  # AniLines repository code

        self.device, self.batch_size = device, batch_size
        self.fp16 = fp16 and device.type == "cuda"
        self.models = {}
        for mode in MODES:
            model = LineExtractor(INPUT_CHANNELS[mode], 1, True)
            model.load_state_dict(torch.load(Path(anilines_dir) / "weights" / f"{mode}.pth", map_location="cpu",
                                             weights_only=True))
            self.models[mode] = model.to(device).eval().requires_grad_(False)

    @torch.no_grad()
    def _run(self, mode: str, batch_uint8: np.ndarray) -> np.ndarray:
        """Batched infer.inference(): 8-px reflect pad, sigmoid output → (B, H, W) uint8."""
        x = torch.from_numpy(batch_uint8).to(self.device).float() / 255.0
        height, width = x.shape[-2:]
        x = F.pad(x, (0, 8 - width % 8, 0, 8 - height % 8), mode="reflect")
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.fp16):
            prediction = self.models[mode](x)
        return (prediction[:, 0, :height, :width].float() * 255 + 0.5).clamp(0, 255).to(torch.uint8).cpu().numpy()

    def __call__(self, images_rgb: List[np.ndarray]) -> Dict[str, List[np.ndarray]]:
        """512×512×3 uint8 images (already cropped) → basic and detail sketches (512×512 uint8)."""
        result = {mode: [] for mode in MODES}
        for start in range(0, len(images_rgb), self.batch_size):
            chunk = images_rgb[start:start + self.batch_size]
            result["basic"] += list(self._run("basic", np.stack([preprocess_basic(r) for r in chunk])))
            result["detail"] += list(self._run("detail", np.stack([preprocess_detail(r) for r in chunk])))
        return result
