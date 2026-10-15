"""SD-VAE latents and CLIP prompt embeddings, identical to 02_preprocessing/04_precompute_latents_clip.ipynb."""
from typing import Dict, List, Tuple

import numpy as np
import torch

from .paths import set_hf_cache

VAE_ID = "stabilityai/sd-vae-ft-mse"
CLIP_ID = "openai/clip-vit-large-patch14"
VAE_SCALE = 0.18215


def make_prompt(artist: str, style: str) -> str:
    """The training prompt template: 'a painting by {artist}, {style}'."""
    return f"a painting by {artist}, {style}"


def split_prompt(prompt: str) -> Tuple[str, str]:
    """'a painting by Claude Monet, Impressionism' → ('Claude Monet', 'Impressionism')."""
    artist, _, style = prompt.removeprefix("a painting by ").rpartition(", ")
    return artist, style


class LatentEncoder:
    """Frozen SD-VAE: posterior mean × 0.18215, as used for every training latent."""

    def __init__(self, device: torch.device, batch_size: int = 16):
        set_hf_cache()
        from diffusers import AutoencoderKL

        self.device, self.batch_size = device, batch_size
        self.vae = AutoencoderKL.from_pretrained(VAE_ID).to(device).eval().requires_grad_(False)

    @torch.no_grad()
    def encode(self, images: List[np.ndarray], grayscale: bool = False) -> torch.Tensor:
        """512×512 uint8 images (RGB, or gray sketches) → (N, 4, 64, 64) fp16 latents on the CPU.
        Sketches are repeated to 3 channels, exactly as for the WikiArt sketches."""
        latents = []
        for start in range(0, len(images), self.batch_size):
            chunk = []
            for image in images[start:start + self.batch_size]:
                array = np.asarray(image)
                if grayscale or array.ndim == 2:
                    array = np.repeat((array if array.ndim == 2 else array[..., 0])[..., None], 3, axis=2)
                chunk.append(torch.from_numpy(array.copy()).permute(2, 0, 1))
            x = torch.stack(chunk).to(self.device).float() / 127.5 - 1.0
            latents.append((self.vae.encode(x).latent_dist.mean * VAE_SCALE).half().cpu())
        return torch.cat(latents)

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Latents → RGB images in [0, 1], (N, 3, 512, 512) on the CPU."""
        images = []
        for start in range(0, len(latents), self.batch_size):
            x = self.vae.decode(latents[start:start + self.batch_size].to(self.device).float() / VAE_SCALE).sample
            images.append(((x.clamp(-1, 1) + 1) / 2).float().cpu())
        return torch.cat(images)


class PromptEncoder:
    """CLIP ViT-L/14 text encoder: 77 token embeddings (cross-attention) + pooled vector (AdaLN).
    Prompts seen in training are taken from clip_text.pt (the exact training embeddings); any other
    text is encoded on the fly with the same settings."""

    def __init__(self, device: torch.device, cache: Dict = None):
        self.device = device
        self.cache = {}
        if cache is not None:
            for i, prompt in enumerate(cache["prompts"]):
                self.cache[prompt] = (cache["tokens"][i], cache["pooled"][i])
        self._tokenizer = self._encoder = None

    def _load(self) -> None:
        set_hf_cache()
        from transformers import CLIPTextModel, CLIPTokenizer

        self._tokenizer = CLIPTokenizer.from_pretrained(CLIP_ID)
        self._encoder = CLIPTextModel.from_pretrained(CLIP_ID).to(self.device).eval().requires_grad_(False)

    @torch.no_grad()
    def __call__(self, prompts: List[str]) -> Dict[str, torch.Tensor]:
        """Prompts → {"tokens": (P, 77, 768), "pooled": (P, 768)} float32 on the CPU."""
        missing = [p for p in dict.fromkeys(prompts) if p not in self.cache]
        if missing:
            if self._encoder is None:
                self._load()
            tokens = self._tokenizer(missing, padding="max_length", max_length=self._tokenizer.model_max_length,
                                     truncation=True, return_tensors="pt").to(self.device)
            output = self._encoder(**tokens)
            for i, prompt in enumerate(missing):
                self.cache[prompt] = (output.last_hidden_state[i].half().cpu(), output.pooler_output[i].half().cpu())
        return {"tokens": torch.stack([self.cache[p][0] for p in prompts]).float(),
                "pooled": torch.stack([self.cache[p][1] for p in prompts]).float()}

    def is_seen(self, prompt: str, training_prompts: List[str]) -> bool:
        return prompt in training_prompts
