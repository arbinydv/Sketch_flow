"""Image loading, size checks and centre crop + resize (same rules as the WikiArt subset)."""
from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image

IMAGE_SIZE = 512
MIN_SHORT_SIDE = 256
MAX_ASPECT = 2.5

ImageInput = Union[str, Path, Image.Image, np.ndarray]


def load_rgb(image: ImageInput) -> Image.Image:
    """Any input (file path, PIL image, H×W×3 or H×W uint8 array) → RGB PIL image."""
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    elif isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    return image.convert("RGB")


def is_usable(image: ImageInput) -> bool:
    """WikiArt subset rule: short side ≥ 256 px and aspect ratio ≤ 2.5 (reads only the header for paths)."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            width, height = opened.size
    else:
        width, height = load_rgb(image).size
    return min(width, height) >= MIN_SHORT_SIDE and max(width, height) / min(width, height) <= MAX_ASPECT


def centre_crop_resize(image: ImageInput, size: int = IMAGE_SIZE) -> Image.Image:
    """Centre square crop → size × size with Lanczos (as for the WikiArt paintings)."""
    image = load_rgb(image)
    side = min(image.size)
    left, top = (image.width - side) // 2, (image.height - side) // 2
    return image.crop((left, top, left + side, top + side)).resize((size, size), Image.LANCZOS)


def to_uint8(image: ImageInput) -> np.ndarray:
    """RGB PIL / path → H×W×3 uint8 array."""
    return np.asarray(load_rgb(image), dtype=np.uint8)
