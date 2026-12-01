"""Any image → crop/resize → AniLines sketches → VAE latents → trained SketchFlow model → paintings.

Notebook use:
    from sketchflow.pipeline import SketchFlowPipeline
    pipe = SketchFlowPipeline(checkpoint="sketchflow_v2_final_ema.pt")
    item = pipe.prepare(["photo.jpg"])[0]                       # preprocessing + sketches + latents
    images = pipe.stylize(item, ["a painting by Claude Monet, Impressionism"], gamma=1.0, seed=0)

Command line (one image, several artists → one PNG grid):
    python 08_scripts/sketchflow/pipeline.py --checkpoint sketchflow_v2_final_ema.pt \
        --image photo.jpg --prompt "a painting by Claude Monet, Impressionism" \
        --prompt "a painting by Rembrandt, Baroque" --out result.png
"""
import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from PIL import Image

if __package__ in (None, ""):                       # allow `python pipeline.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "sketchflow"

from .encoders import LatentEncoder, PromptEncoder, split_prompt  # noqa: E402
from .paths import MSCOCO_DIR, WIKIART_DIR, WIKIART_LATENT_DIR, default_device  # noqa: E402
from .preprocess import centre_crop_resize, to_uint8  # noqa: E402
from .sketch import MIN_DETAIL_INK, SketchExtractor, ink_ratio  # noqa: E402


@dataclass
class PreparedInput:
    """One model-ready input: the 512 px image, both sketches and their VAE latents (4×64×64 each)."""

    name: str
    image: np.ndarray                       # 512×512×3 uint8
    basic: np.ndarray                       # 512×512 uint8 sketch
    detail: np.ndarray                      # 512×512 uint8 sketch (the flow's starting point)
    latents: Dict[str, torch.Tensor] = field(default_factory=dict)   # "image", "basic", "detail"
    own_prompt: Optional[str] = None        # set for WikiArt paintings

    @property
    def detail_ink(self) -> float:
        return ink_ratio(self.detail)

    @property
    def usable(self) -> bool:
        """Same QC rule as the training data: the detail sketch must not be near-blank."""
        return self.detail_ink >= MIN_DETAIL_INK


class SketchFlowPipeline:
    """Shared preprocessing + a trained model. Components load lazily, so data preparation
    (``model=False``) never needs a checkpoint and inference on stored inputs never loads AniLines."""

    def __init__(self, run_name: Optional[str] = "sketchflow_v2", checkpoint: str = "ema_0003000.pt",
                 device: Optional[torch.device] = None, model: bool = True):
        self.device = device or default_device()
        self._sketcher = self._vae = None
        clip_cache = WIKIART_LATENT_DIR / "clip_text.pt"
        cache = torch.load(clip_cache, map_location="cpu", weights_only=False) if clip_cache.exists() else None
        self.training_prompts: List[str] = list(cache["prompts"]) if cache else []
        self.prompts = PromptEncoder(self.device, cache)
        self.model = self.info = None
        if model and (run_name or Path(checkpoint).expanduser().is_file()):
            from .model import load_run
            self.model, self.info = load_run(run_name, self.device, checkpoint)

    # ── components ────────────────────────────────────────────────────────────
    @property
    def sketcher(self) -> SketchExtractor:
        if self._sketcher is None:
            self._sketcher = SketchExtractor(self.device)
        return self._sketcher

    @property
    def vae(self) -> LatentEncoder:
        if self._vae is None:
            self._vae = LatentEncoder(self.device)
        return self._vae

    # ── preprocessing: any image → model-ready input ─────────────────────────
    def prepare(self, images: Sequence, names: Optional[Sequence[str]] = None) -> List[PreparedInput]:
        """Paths / PIL images / arrays → centre crop 512 → AniLines basic + detail → VAE latents."""
        names = list(names) if names else [Path(i).stem if isinstance(i, (str, Path)) else f"image_{k}"
                                           for k, i in enumerate(images)]
        rgb = [to_uint8(centre_crop_resize(image)) for image in images]
        sketches = self.sketcher(rgb)
        latents = {"image": self.vae.encode(rgb), "basic": self.vae.encode(sketches["basic"], grayscale=True),
                   "detail": self.vae.encode(sketches["detail"], grayscale=True)}
        return [PreparedInput(name, rgb[k], sketches["basic"][k], sketches["detail"][k],
                              {key: value[k] for key, value in latents.items()}) for k, name in enumerate(names)]

    # ── stored inputs (prepared once on disk) ────────────────────────────────
    def load_mscoco(self, indices: Optional[Sequence[int]] = None) -> List[PreparedInput]:
        """Inputs from data/mscoco_sketch (02_preprocessing/05_prepare_mscoco_sketches.ipynb)."""
        data = torch.load(MSCOCO_DIR / "latents" / "mscoco.pt", map_location="cpu", weights_only=False)
        indices = range(len(data["image_ids"])) if indices is None else indices
        items = []
        for k in indices:
            image_id = data["image_ids"][k]
            read = lambda folder: np.asarray(Image.open(MSCOCO_DIR / folder / f"{image_id}.png"))
            items.append(PreparedInput(image_id, read("images"), read("sketch_basic"), read("sketch_detail"),
                                       {"image": data["photo"][k], "basic": data["basic"][k], "detail": data["detail"][k]}))
        return items

    def load_wikiart(self, split: str = "test", indices: Optional[Sequence[int]] = None) -> List[PreparedInput]:
        """Inputs from data/wikiart_sketch/<split> with their own training prompt."""
        data = torch.load(WIKIART_LATENT_DIR / f"{split}.pt", map_location="cpu", weights_only=False)
        indices = range(len(data["image_ids"])) if indices is None else indices
        items = []
        for k in indices:
            folder = WIKIART_DIR / split / data["image_ids"][k]
            read = lambda path, mode: np.asarray(Image.open(path).convert(mode))
            original = next(folder.glob("original.*"), folder / "original.png")
            items.append(PreparedInput(data["image_ids"][k], read(original, "RGB"), read(folder / "sketch_basic.png", "L"),
                                       read(folder / "sketch_detail.png", "L"),
                                       {"image": data["painting"][k], "basic": data["basic"][k], "detail": data["detail"][k]},
                                       own_prompt=self.training_prompts[int(data["prompt_index"][k])]))
        return items

    # ── inference ────────────────────────────────────────────────────────────
    def stylize(self, item: PreparedInput, prompts: List[str], gamma: float = 1.0, nfe: int = 25,
                seed: int = 0) -> torch.Tensor:
        """One input × several prompts (same sketch, same noise) → (len(prompts), 3, 512, 512) in [0, 1]."""
        from .model import sample

        assert self.model is not None, "create the pipeline with a run_name to generate images"
        k = len(prompts)
        latents = {key: item.latents[key].float()[None].repeat(k, 1, 1, 1) for key in ("basic", "detail")}
        out = sample(self.model, self.info, latents, self.prompts(prompts), gamma=gamma, nfe=nfe, noise_seed=seed)
        return self.vae.decode(out)

    def unseen_prompts(self, prompts: List[str]) -> List[str]:
        """Prompts the model never saw in training (still usable: CLIP encodes them on the fly)."""
        return [p for p in prompts if p not in self.training_prompts]


def save_grid(item: PreparedInput, images: torch.Tensor, prompts: List[str], path: Path, title: str = "") -> None:
    """Input, both sketches, then one column per prompt → PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [(item.image, "input"), (item.basic, "basic sketch"), (item.detail, "detail sketch\n(flow start)")]
    panels += [(img.permute(1, 2, 0).numpy(), "\n".join(split_prompt(p))) for img, p in zip(images, prompts)]
    fig, axes = plt.subplots(1, len(panels), figsize=(2.2 * len(panels), 2.9), squeeze=False)
    for axis, (image, label) in zip(axes[0], panels):
        axis.imshow(image, cmap="gray" if np.asarray(image).ndim == 2 else None, vmin=0, vmax=255 if np.asarray(image).dtype == np.uint8 else 1)
        axis.set_title(label, fontsize=8); axis.set_xticks([]); axis.set_yticks([])
    fig.suptitle(title or item.name, fontsize=10)
    plt.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Stylise one image with a trained SketchFlow run")
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--prompt", action="append", required=True, help="repeat for several artists")
    parser.add_argument("--run", default="sketchflow_v2")
    parser.add_argument("--checkpoint", default="ema_0003000.pt")
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--nfe", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("stylized.png"))
    args = parser.parse_args(argv)

    pipe = SketchFlowPipeline(args.run, args.checkpoint)
    item = pipe.prepare([args.image])[0]
    if not item.usable:
        print(f"warning: the detail sketch is nearly blank (ink {item.detail_ink:.4f}); results will be weak")
    for prompt in pipe.unseen_prompts(args.prompt):
        print(f"note: prompt not seen in training: {prompt}")
    images = pipe.stylize(item, args.prompt, gamma=args.gamma, nfe=args.nfe, seed=args.seed)
    save_grid(item, images, args.prompt, args.out, f"{args.run} · γ = {args.gamma:g} · seed {args.seed}")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
