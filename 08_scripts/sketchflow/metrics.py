"""Evaluation helpers shared by inference and evaluation notebooks."""
from typing import List

import torch
import torch.nn.functional as F

from .encoders import CLIP_ID
from .paths import set_hf_cache

CLIP_MEAN = torch.tensor([0.4815, 0.4578, 0.4082]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.2686, 0.2613, 0.2758]).view(1, 3, 1, 1)


class CLIPScorer:
    """CLIP ViT-L/14 image and text embeddings (unit length), via the encoders' pooled output and
    projection layers, which works across transformers versions."""

    def __init__(self, device: torch.device, batch_size: int = 64):
        set_hf_cache()
        from transformers import CLIPModel, CLIPTokenizer

        self.device, self.batch_size = device, batch_size
        self.model = CLIPModel.from_pretrained(CLIP_ID).to(device).eval().requires_grad_(False)
        self.tokenizer = CLIPTokenizer.from_pretrained(CLIP_ID)

    @torch.no_grad()
    def image_features(self, images: torch.Tensor) -> torch.Tensor:
        """(N, 3, H, W) RGB in [0, 1] → (N, 768) unit vectors on the CPU."""
        x = F.interpolate(images.float(), size=224, mode="bicubic", align_corners=False).clamp(0, 1)
        x = (x - CLIP_MEAN) / CLIP_STD
        out = [self.model.visual_projection(self.model.vision_model(pixel_values=x[s:s + self.batch_size].to(self.device))[1])
               for s in range(0, len(x), self.batch_size)]
        return F.normalize(torch.cat(out).float(), dim=-1).cpu()

    @torch.no_grad()
    def text_features(self, prompts: List[str]) -> torch.Tensor:
        """Prompts → (P, 768) unit vectors on the CPU."""
        tokens = self.tokenizer(prompts, padding=True, truncation=True, return_tensors="pt").to(self.device)
        pooled = self.model.text_model(input_ids=tokens["input_ids"], attention_mask=tokens["attention_mask"])[1]
        return F.normalize(self.model.text_projection(pooled).float(), dim=-1).cpu()

    def score(self, images: torch.Tensor, prompts: List[str]) -> torch.Tensor:
        """CLIP-Score per image with its own prompt: 100 × cosine."""
        return 100 * (self.image_features(images) * self.text_features(prompts)).sum(-1)
