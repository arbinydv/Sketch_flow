"""Paint the 50 × 50 SketchFlow benchmark with one comparison method (external baselines).

The plan (50 content paintings, 50 artists with one fixed reference painting each) is written by
06_evaluation/10_benchmark_50x50.ipynb. Every method gets the same content painting and the same style
target, in the form the method expects:

    method          content input          style input
    AdaIN           source painting        reference painting of the target artist
    WCT             source painting        reference painting of the target artist
    ArtFlow-AdaIN   source painting        reference painting of the target artist
    ArtFlow-WCT     source painting        reference painting of the target artist
    TxST            source painting        artist name (TxST's own text input)
    CLIPStyler      source painting        text "a painting by {artist}" (per-image optimisation)
    DEADiff         Canny map of painting  reference painting of the target artist (SD 1.5 + ControlNet)

All outputs are 512 × 512 PNG files:
    results/benchmark_50x50/outputs/<method>/<image_id>__s<jj>.png        (jj = style index 00–49)
Per-image GPU time of the stylisation call (CUDA-synchronised, without file I/O, first image of the
process excluded as warm-up):
    results/benchmark_50x50/timing/<method>__part<first style>-<last style>.json

Usage (GPU node; see 06_evaluation/run_benchmark.sh and run_benchmark_clipstyler.sh):
    python 05_inference/run_benchmark_baselines.py --method adain
    python 05_inference/run_benchmark_baselines.py --method clipstyler --styles 7      # one Slurm array task
    own-artist set of another plan (each content row carries its style_index), written outside the benchmark:
    python 05_inference/run_benchmark_baselines.py --method txst --plan-dir <dir> --out-root <dir> --own-style-only
The script is resumable: existing images are skipped.
"""
import argparse
import importlib
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

PROJAPPL = Path(os.environ.get("SKETCHFLOW_PROJAPPL", "/projappl/project_2009907/sketch_flow"))
SCRATCH = Path(os.environ.get("SKETCHFLOW_SCRATCH", "/scratch/project_2009907/sketch_flow"))
REPOS = PROJAPPL / "07_experiments" / "baselines" / "repos"
TXST_DIR = PROJAPPL / "03_models" / "external" / "TxST"
BENCH = SCRATCH / "results" / "benchmark_50x50"
METHODS = ("adain", "wct", "artflow_adain", "artflow_wct", "txst", "clipstyler", "deadiff")
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)

# signature of every method: (content (1,3,H,W) in [0,1], style image (1,3,H,W) in [0,1], style text) → (3,H,W) in [0,1]
Stylise = Callable[[torch.Tensor, torch.Tensor, str], torch.Tensor]


def parse_args() -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--styles", default="all", help="style indices: 'all', '7', '0-9' or 'array' (the Slurm array task id)")
    parser.add_argument("--limit-contents", type=int, default=0, help="smoke test: only the first N contents")
    parser.add_argument("--plan-dir", default="", help="folder with contents.csv / styles.csv (default: the 50 × 50 plan)")
    parser.add_argument("--out-root", default="", help="writes outputs/<method>/ and timing/ here (default: the benchmark)")
    parser.add_argument("--own-style-only", action="store_true",
                        help="paint only the pairs whose content row names this style in its style_index column")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--wct-alpha", type=float, default=0.6, help="WCT content/style blend (paper default 0.6)")
    parser.add_argument("--clipstyler-steps", type=int, default=200, help="official default 200")
    parser.add_argument("--clipstyler-source", default="a painting",
                        help="source text of the CLIP direction; the content is a painting, so the direction "
                             "'a painting' → 'a painting by {artist}' isolates the artist")
    return parser.parse_args()


# ── image helpers ─────────────────────────────────────────────────────────────
def load_square(path: Path, size: int, device: torch.device) -> torch.Tensor:
    """Image file → centre crop to a square → size × size → (1, 3, size, size) in [0, 1]."""
    image = Image.open(path).convert("RGB")
    side = min(image.size)
    left, top = (image.width - side) // 2, (image.height - side) // 2
    image = image.crop((left, top, left + side, top + side)).resize((size, size), Image.BICUBIC)
    array = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255
    return array.unsqueeze(0).to(device)


def save_png(image: torch.Tensor, path: Path, size: int) -> None:
    """(3, H, W) in [0, 1] → size × size PNG."""
    image = image.detach().float().clamp(0, 1)
    if image.shape[-2:] != (size, size):
        image = F.interpolate(image[None], size=(size, size), mode="bicubic", align_corners=False)[0].clamp(0, 1)
    array = (image.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    Image.fromarray(array).save(path)


def enter_repo(folder: Path) -> None:
    """Old repos load weights with relative paths and import plain module names: run from inside the repo."""
    if not folder.is_dir():
        raise FileNotFoundError(f"{folder} missing – run 07_experiments/baselines/setup_baselines.sh first")
    os.chdir(folder)
    sys.path.insert(0, str(folder))


# ── methods (each builds the authors' network with the authors' weights) ─────
def build_adain(device: torch.device, args: argparse.Namespace) -> Stylise:
    """AdaIN (Huang & Belongie 2017), PyTorch port naoto0804/pytorch-AdaIN, alpha = 1 (official default)."""
    enter_repo(REPOS / "pytorch-AdaIN")
    net = importlib.import_module("net")
    adain = importlib.import_module("function").adaptive_instance_normalization
    decoder, vgg = net.decoder, net.vgg
    decoder.load_state_dict(torch.load("models/decoder.pth", map_location="cpu"))
    vgg.load_state_dict(torch.load("models/vgg_normalised.pth", map_location="cpu"))
    vgg = nn.Sequential(*list(vgg.children())[:31]).to(device).eval()
    decoder = decoder.to(device).eval()

    @torch.no_grad()
    def run(content: torch.Tensor, style: torch.Tensor, text: str) -> torch.Tensor:
        return decoder(adain(vgg(content), vgg(style)))[0].clamp(0, 1)
    return run


def build_wct(device: torch.device, args: argparse.Namespace) -> Stylise:
    """Universal style transfer via WCT (Li et al. 2017), multi-level, pietrocarbo/deep-transfer port.
    SVD stays on the CPU in double precision, as in the authors' code."""
    enter_repo(REPOS / "deep-transfer")
    # deep-transfer imports "models.autoencoder_vgg19..." from a folder without __init__.py; any installed
    # package called "models" then wins over it. Make the folders regular packages so the repo's copy is used.
    for folder in [Path("models"), Path("models/autoencoder_vgg19"), *Path("models/autoencoder_vgg19").glob("vgg19_*")]:
        init = folder / "__init__.py"
        if folder.is_dir() and not init.exists():
            init.touch()
    for name in [n for n in sys.modules if n == "models" or n.startswith("models.")]:
        del sys.modules[name]
    autoencoder = importlib.import_module("autoencoder")
    options = SimpleNamespace(device=device, alpha=args.wct_alpha, beta=0.5, mask=None)
    model = autoencoder.MultiLevelWCT(options).to(device).eval()

    @torch.no_grad()
    def run(content: torch.Tensor, style: torch.Tensor, text: str) -> torch.Tensor:
        return model(content, style)[0].clamp(0, 1)
    return run


def build_artflow(device: torch.device, operator: str) -> Stylise:
    """ArtFlow (An et al. 2021): reversible flow, content and style through the same Glow network."""
    enter_repo(REPOS / "ArtFlow")
    glow_module = importlib.import_module("glow_adain" if operator == "adain" else "glow_wct")
    glow = glow_module.Glow(3, 8, 2, affine=False, conv_lu=True)      # n_flow 8, n_block 2 as in test_*.sh
    folder = {"adain": "ArtFlow-AdaIN", "wct": "ArtFlow-WCT"}[operator]
    checkpoint = torch.load(Path("experiments") / folder / "glow.pth", map_location="cpu", weights_only=False)
    glow.load_state_dict(checkpoint["state_dict"])
    glow = glow.to(device).eval()

    @torch.no_grad()
    def run(content: torch.Tensor, style: torch.Tensor, text: str) -> torch.Tensor:
        z_content = glow(content, forward=True)
        z_style = glow(style, forward=True)
        return glow(z_content, forward=False, style=z_style)[0].clamp(0, 1)
    return run


def build_txst(device: torch.device, args: argparse.Namespace) -> Stylise:
    """TxST (Liu et al. 2023), published wikiart_all weights; style = lower-case artist name,
    pre- and post-processing as in the authors' demo (same as 05_inference/run_txst_baseline.py)."""
    enter_repo(TXST_DIR)
    sys.path.insert(0, str(TXST_DIR / "lib" / "CLIP"))
    sys.path.append(str(TXST_DIR / "lib" / "compat"))
    StyleTransfer = importlib.import_module("model_define").StyleTransfer
    clip = importlib.import_module("clip")
    from torchvision.transforms.functional import adjust_contrast

    model = StyleTransfer()
    state = torch.load(TXST_DIR / "models" / "wikiart_all.ckpt", map_location="cpu", weights_only=False)
    missing, _ = model.load_state_dict(state["state_dict"], strict=False)
    if [k for k in missing if not k.startswith("vgg_feat")]:
        raise RuntimeError("TxST weights incomplete")
    model = model.to(device).eval()
    mean, std = IMAGENET_MEAN.to(device), IMAGENET_STD.to(device)

    @torch.no_grad()
    def run(content: torch.Tensor, style: torch.Tensor, text: str) -> torch.Tensor:
        x = (content - mean) / std
        content_features = model.encoder(x)
        content_clip = model.text_editor.encode_img(x)
        tokens = clip.tokenize([text.lower()]).to(device)
        text_clip = model.text_editor.forward(tokens)["raw_feat"].unsqueeze(1)
        out = model.decoder(model.transform(content_clip["raw_feat"], text_clip, content_features))
        return adjust_contrast((out * std + mean).clamp(0, 1), 1.5)[0].clamp(0, 1)
    return run


def build_clipstyler(device: torch.device, args: argparse.Namespace) -> Stylise:
    """CLIPStyler (Kwon & Ye 2022), cyclomon/CLIPstyler: a small U-Net (the authors' StyleNet) is optimised
    for every content–text pair. Losses and hyper-parameters are the official defaults: 200 steps, Adam 5e-4
    halved after 100 steps, 64 random 128-px crops with perspective augmentation, patch threshold 0.7,
    weights patch 9000 / global direction 500 / content 150 / total variation 2e-3, VGG-19 conv4_2 + conv5_2
    content loss. CLIP ViT-B/32 is loaded from Hugging Face (same weights as the authors' openai/clip)."""
    import torchvision
    import torchvision.transforms as T
    from transformers import CLIPModel, CLIPTokenizer

    enter_repo(REPOS / "CLIPstyler")
    UNet = importlib.import_module("StyleNet").UNet
    try:
        templates = importlib.import_module("template").imagenet_templates
    except (ImportError, AttributeError):
        templates = ["a photo of a {}.", "a rendering of a {}.", "a painting of a {}.", "art of the {}."]

    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval().requires_grad_(False)
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    vgg = torchvision.models.vgg19(weights="IMAGENET1K_V1").features.to(device).eval().requires_grad_(False)
    content_layers = (21, 30)                                       # conv4_2, conv5_2 in torchvision indexing
    clip_mean, clip_std = CLIP_MEAN.to(device), CLIP_STD.to(device)
    net_mean, net_std = IMAGENET_MEAN.to(device), IMAGENET_STD.to(device)
    augment = T.Compose([T.RandomPerspective(fill=0, p=1, distortion_scale=0.5), T.Resize(224, antialias=True)])
    crop = T.RandomCrop(128)

    def clip_image(x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=224, mode="bicubic", align_corners=False)
        pooled = clip_model.vision_model(pixel_values=(x - clip_mean) / clip_std)[1]     # works in every
        return F.normalize(clip_model.visual_projection(pooled), dim=-1)                 # transformers version

    @torch.no_grad()
    def clip_text(text: str) -> torch.Tensor:
        tokens = tokenizer([t.format(text) for t in templates], padding=True, return_tensors="pt").to(device)
        pooled = clip_model.text_model(input_ids=tokens["input_ids"], attention_mask=tokens["attention_mask"])[1]
        features = F.normalize(clip_model.text_projection(pooled), dim=-1).mean(0, keepdim=True)
        return F.normalize(features, dim=-1)

    def vgg_features(x: torch.Tensor) -> List[torch.Tensor]:
        out, x = [], (x - net_mean) / net_std
        for index, layer in enumerate(vgg[:max(content_layers) + 1]):
            x = layer(x)
            if index in content_layers:
                out.append(x)
        return out

    def total_variation(x: torch.Tensor) -> torch.Tensor:
        return (torch.norm(x[:, :, :, :-1] - x[:, :, :, 1:]) + torch.norm(x[:, :, :-1, :] - x[:, :, 1:, :])
                + torch.norm(x[:, :, 1:, :-1] - x[:, :, :-1, 1:]) + torch.norm(x[:, :, :-1, :-1] - x[:, :, 1:, 1:]))

    source_text = clip_text(args.clipstyler_source)
    text_cache = {}

    def run(content: torch.Tensor, style: torch.Tensor, text: str) -> torch.Tensor:
        if text not in text_cache:
            text_cache[text] = F.normalize(clip_text(text) - source_text, dim=-1)
        text_direction = text_cache[text]
        with torch.no_grad():
            content_targets = vgg_features(content)
            source_image = clip_image(content)
        net = UNet().to(device)
        optimiser = torch.optim.Adam(net.parameters(), lr=5e-4)
        scheduler = torch.optim.lr_scheduler.StepLR(optimiser, step_size=100, gamma=0.5)
        for _ in range(args.clipstyler_steps):
            target = net(content, use_sigmoid=True)
            loss_content = sum(torch.mean((a - b) ** 2) for a, b in zip(vgg_features(target), content_targets))
            patches = torch.cat([augment(crop(target)) for _ in range(64)])
            patch_direction = F.normalize(clip_image(patches) - source_image, dim=-1)
            loss_patch = 1 - torch.cosine_similarity(patch_direction, text_direction, dim=1)
            loss_patch = torch.where(loss_patch < 0.7, torch.zeros_like(loss_patch), loss_patch).mean()
            global_direction = F.normalize(clip_image(target) - source_image, dim=-1)
            loss_global = (1 - torch.cosine_similarity(global_direction, text_direction, dim=1)).mean()
            loss = 9000 * loss_patch + 500 * loss_global + 150 * loss_content + 2e-3 * total_variation(target)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            scheduler.step()
        with torch.no_grad():
            return net(content, use_sigmoid=True)[0].clamp(0, 1)
    return run


def build_deadiff(device: torch.device, args: argparse.Namespace) -> Stylise:
    """DEADiff (Qi et al. 2024) for style transfer: the authors' Canny-ControlNet mode (scripts/app_canny_control.py)
    without the Gradio UI. Content = Canny edges (100/200) of the content painting, style = reference painting through
    the style Q-Former (subject text "style"), the authors' default prompt and negative prompt, DDIM 50 steps,
    guidance 8, image weight 1.0, 512 × 512. Needs the DEADiff environment: 07_experiments/baselines/setup_deadiff.sh."""
    enter_repo(REPOS / "DEADiff")
    from omegaconf import OmegaConf
    from ldm.util import instantiate_from_config
    from ldm.models.diffusion.ddim import DDIMSampler
    from ldm.controlnet.annotator.util import HWC3, resize_image
    from ldm.controlnet.annotator.canny import CannyDetector

    config = OmegaConf.load("configs/inference_deadiff_control_512x512.yaml")
    config.model.params.control_stage_config.params.ckpt_path = "pretrained/control_sd15_canny.pth"
    model = instantiate_from_config(config.model)
    state = torch.load("pretrained/deadiff_v1.ckpt", map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(state["state_dict"], strict=False)
    print(f"  DEADiff: {len(missing)} missing / {len(unexpected)} unexpected keys (ControlNet comes from its own file)")
    model = model.to(device).eval()
    sampler, canny = DDIMSampler(model), CannyDetector()
    prompt = "best quality, extremely detailed"
    negative = ("over-exposure, under-exposure, saturated, duplicate, out of frame, lowres, cropped, worst quality, "
                "low quality, jpeg artifacts, morbid, mutilated, out of frame, ugly, bad anatomy, bad proportions, "
                "deformed, blurry, duplicate")

    @torch.no_grad()
    def run(content: torch.Tensor, style: torch.Tensor, text: str) -> torch.Tensor:
        content_uint8 = (content[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
        image = resize_image(HWC3(content_uint8), args.size)
        height, width = image.shape[:2]
        edges = HWC3(canny(image, 100, 200))
        control = (torch.from_numpy(edges.copy()).float().to(device) / 255.0).permute(2, 0, 1)[None]
        style_224 = F.interpolate(style, size=(224, 224), mode="bicubic", align_corners=False, antialias=True)
        with torch.autocast("cuda"), model.ema_scope():
            uncond = model.get_learned_conditioning({"target_text": [negative], "subject_text": "style"})
            cond = model.get_learned_conditioning({"target_text": [prompt], "inp_image": 2 * (style_224 - 0.5),
                                                   "subject_text": ["style"]})
            samples, _ = sampler.sample(S=50, conditioning={"c_concat": [control], "c_crossattn": cond}, batch_size=1,
                                        shape=[4, height // 8, width // 8], verbose=False,
                                        unconditional_guidance_scale=8.0,
                                        unconditional_conditioning={"c_concat": [control], "c_crossattn": [uncond, uncond]},
                                        img_weight=1.0)
            images = model.decode_first_stage(samples)
        return ((images.float() + 1) / 2).clamp(0, 1)[0]
    return run


def build(method: str, device: torch.device, args: argparse.Namespace) -> Stylise:
    """The stylisation function of one method."""
    if method == "artflow_adain":
        return build_artflow(device, "adain")
    if method == "artflow_wct":
        return build_artflow(device, "wct")
    return {"adain": build_adain, "wct": build_wct, "txst": build_txst, "clipstyler": build_clipstyler,
            "deadiff": build_deadiff}[method](device, args)


# ── main loop ─────────────────────────────────────────────────────────────────
def style_range(spec: str, n_styles: int) -> List[int]:
    """'all' | '7' | '0-9' | 'array' (= $SLURM_ARRAY_TASK_ID) → list of style indices."""
    if spec == "array":
        spec = os.environ["SLURM_ARRAY_TASK_ID"]
    if spec == "all":
        return list(range(n_styles))
    if "-" in spec:
        first, last = (int(v) for v in spec.split("-"))
        return list(range(first, min(last, n_styles - 1) + 1))
    return [int(spec)]


def main() -> None:
    """Paint every (content, style) pair of the requested styles with one method."""
    args = parse_args()
    plan_dir = Path(args.plan_dir) if args.plan_dir else BENCH / "plan"
    root = Path(args.out_root) if args.out_root else BENCH
    contents = pd.read_csv(plan_dir / "contents.csv").sort_values("content_index")
    if args.limit_contents:
        contents = contents.head(args.limit_contents)
    styles = pd.read_csv(plan_dir / "styles.csv").sort_values("style_index")
    chosen = styles.style_index.tolist() if args.styles == "all" else style_range(args.styles, len(styles))
    out_dir = root / "outputs" / args.method
    timing_dir = root / "timing"
    out_dir.mkdir(parents=True, exist_ok=True)
    timing_dir.mkdir(parents=True, exist_ok=True)

    todo = [(c, s) for s in styles.itertuples() if s.style_index in chosen for c in contents.itertuples()
            if not (args.own_style_only and int(c.style_index) != int(s.style_index))
            and not (out_dir / f"{c.image_id}__s{s.style_index:02d}.png").exists()]
    print(f"{args.method}: styles {chosen[0]}–{chosen[-1]}, {len(todo)} images to paint")
    if not todo:
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    stylise = build(args.method, device, args)
    load_seconds = time.perf_counter() - t0
    print(f"  model ready in {load_seconds:.1f} s on {torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu'}")

    content_cache, style_cache, seconds = {}, {}, []
    for n, (c, s) in enumerate(todo, 1):
        if c.content_index not in content_cache:
            content_cache[c.content_index] = load_square(Path(c.painting), args.size, device)
        if s.style_index not in style_cache:
            style_cache = {s.style_index: load_square(Path(s.reference), args.size, device)}   # one style at a time
        torch.manual_seed(args.seed + 1000 * int(c.content_index) + int(s.style_index))
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        image = stylise(content_cache[c.content_index], style_cache[s.style_index], f"a painting by {s.artist}"
                        if args.method == "clipstyler" else s.artist)
        if device.type == "cuda":
            torch.cuda.synchronize()
        if n > 1:                                                     # first call = warm-up
            seconds.append(time.perf_counter() - start)
        save_png(image, out_dir / f"{c.image_id}__s{s.style_index:02d}.png", args.size)
        if n % 50 == 0 or n == len(todo):
            print(f"  {n}/{len(todo)} done, median {np.median(seconds) if seconds else float('nan'):.3f} s/image",
                  flush=True)

    record = {"method": args.method, "styles": [chosen[0], chosen[-1]], "seconds": seconds,
              "load_seconds": load_seconds, "size": args.size,
              "gpu": torch.cuda.get_device_name() if device.type == "cuda" else "cpu"}
    (timing_dir / f"{args.method}__part{chosen[0]:02d}-{chosen[-1]:02d}.json").write_text(json.dumps(record))
    print("done:", out_dir)


if __name__ == "__main__":
    main()
