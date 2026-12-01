"""SketchFlow evaluation suite (research plan §7): FID, KID, LPIPS, SSIM, CLIP score and Gram style loss.

One call evaluates ONE trained run (E2, an ablation, or a fine-tune such as D010) in two settings:

  recon  WikiArt test set (1,049 pairs), each sketch with its OWN prompt.
         Compared with the real target painting:
           fid / kid          distribution of outputs vs the 1,049 real test paintings (Inception features)
           lpips, ssim        output vs its own target painting
           ssim_sketch        edge map of the output vs the input detail sketch (structure kept);
                              ssim_sketch_real = the same for the real painting (ceiling)
           clip_score         100 · cos(CLIP image, CLIP text of the prompt)
           gram               VGG-19 Gram distance (relu1_2…relu4_1, L1) to the target painting

  style  Style transfer: 100 WikiArt test paintings + the MS-COCO photos × 10 target artists
         (per style, the artist with the most training paintings; pairs with source artist = target are skipped).
           clip_score         100 · cos(output, text "a painting by <target>, <style>")
           clip_content       100 · cos(output, input image)                     (content kept)
           lpips_content      LPIPS(output, input image)                          (content kept, lower = closer)
           ssim_content       SSIM(output, input image); ssim_sketch as above vs the input sketch
           gram_style         mean Gram distance to 8 real paintings of the target artist (plan's style loss)
           artist_acc         nearest artist centroid (CLIP, training paintings) is the target
           fid / kid          outputs vs the training paintings of the 10 target artists (pooled);
                              kid_per_artist = KID per target artist, averaged

All images are compared at 256 × 256. Generation: Euler, --nfe steps (25), guidance --gamma (1.0), fixed noise
seeds, so every model sees the same noise. Generated images are kept as PNGs for later metrics and figures.

Outputs: /scratch/project_2009907/sketch_flow/results/eval_suite/<label>/
         summary.json, recon_per_image.csv, style_per_image.csv, images/{recon,style}/*.png, samples_*.png
         --aggregate writes results/eval_suite/summary_table.{csv,md} from every summary.json.

Usage (Slurm): see run_eval.sh in this folder.
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "04_training"))
import common  # noqa: E402  (frozen networks, pixel/CLIP banks, VGG features: single source)

tsf = common.tsf
RESULTS_DIR = common.SCRATCH_ROOT / "results" / "eval_suite"
COCO_DIR = common.SCRATCH_ROOT / "data" / "mscoco_sketch"
METRIC_CACHE = RESULTS_DIR / "_cache"
EVAL_SIZE = 256
SKETCH_CHANNELS = {"basic+detail": ["basic", "detail"], "basic": ["basic"], "detail": ["detail"], "none": []}


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
def parse_args(argv=None) -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add = parser.add_argument
    add("--run", help="run folder under experiments/ (e.g. main_b2_noise, abl_notext, e2ft_D010)")
    add("--checkpoint", default="ema_0025000.pt", help="checkpoint in <run>/checkpoints/")
    add("--label", default="", help="name of the result folder (default: the run name)")
    add("--settings", default="recon,style", help="comma list: recon, style")
    add("--recon-split", default="test", choices=["val", "test"],
        help="WikiArt split of the recon setting: val for choosing a checkpoint, test for reporting")
    add("--gamma", type=float, default=1.0, help="classifier-free guidance scale")
    add("--nfe", type=int, default=25, help="Euler steps")
    add("--batch", type=int, default=32)
    add("--seed", type=int, default=0)
    add("--style-wikiart", type=int, default=100, help="WikiArt test paintings used as style-transfer inputs")
    add("--style-coco", type=int, default=100, help="MS-COCO photos used as style-transfer inputs (max available)")
    add("--gram-refs", type=int, default=8, help="real paintings per target artist for the Gram style loss")
    add("--limit", type=int, default=0, help="smoke test: cap recon images and style inputs")
    add("--no-save-images", action="store_true")
    add("--no-bf16", action="store_true")
    add("--aggregate", action="store_true", help="only build the summary table from existing results")
    add("--check", action="store_true", help="check packages, data files and metric weights, then exit")
    add("--time-left", default="", help="(passed by run_eval.sh; unused)")
    args = parser.parse_args(argv)
    if not (args.aggregate or args.check) and not args.run:
        parser.error("--run is required (or use --aggregate / --check)")
    args.label = args.label or args.run
    args.settings = [s.strip() for s in args.settings.split(",") if s.strip()]
    return args


# ─────────────────────────────────────────────────────────────────────────────
# Metric building blocks
# ─────────────────────────────────────────────────────────────────────────────
def to_m11(images_uint8: torch.Tensor) -> torch.Tensor:
    """uint8 (N, C, H, W) → float in [-1, 1]."""
    return images_uint8.float() / 127.5 - 1.0


def to_uint8(images_m11: torch.Tensor) -> torch.Tensor:
    """float in [-1, 1] → uint8, on the CPU."""
    return ((images_m11.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).cpu()


def ssim(a: torch.Tensor, b: torch.Tensor, window: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Per-image SSIM of float images in [0, 1], shape (N, C, H, W), Gaussian window (Wang et al. 2004)."""
    coords = torch.arange(window, dtype=torch.float32, device=a.device) - window // 2
    g = torch.exp(-coords ** 2 / (2 * sigma ** 2))
    g = (g / g.sum())
    kernel = (g[:, None] * g[None, :]).expand(a.shape[1], 1, window, window).contiguous()
    pad = lambda x: F.pad(x, [window // 2] * 4, mode="reflect")  # noqa: E731
    blur = lambda x: F.conv2d(pad(x), kernel, groups=a.shape[1])  # noqa: E731
    mu_a, mu_b = blur(a), blur(b)
    var_a, var_b = blur(a * a) - mu_a ** 2, blur(b * b) - mu_b ** 2
    cov = blur(a * b) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    score = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))
    return score.mean(dim=(1, 2, 3))


def edge_map(images_m11: torch.Tensor) -> torch.Tensor:
    """Sketch-like edge map in [0, 1]: 1 − min-max Sobel magnitude of the luminance (dark lines on white)."""
    x = (images_m11.float() + 1) / 2
    gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2])[:, None]
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=x.device)[None, None]
    padded = F.pad(gray, [1, 1, 1, 1], mode="reflect")
    gx, gy = F.conv2d(padded, kx), F.conv2d(padded, kx.transpose(-1, -2))
    magnitude = torch.sqrt(gx ** 2 + gy ** 2)
    magnitude = magnitude / magnitude.amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-8)
    return 1.0 - magnitude


def gram_matrices(frozen, images_m11: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Normalised Gram matrices of the VGG-19 layers used in training (relu1_2 … relu4_1)."""
    features = common.vgg_features(frozen, images_m11)
    with torch.autocast(images_m11.device.type, enabled=False):     # Gram products in fp32 (bf16 is too coarse,
        return {name: common.gram(f.float()) for name, f in features.items()}   # and cdist has no bf16 CUDA kernel)


def gram_distance(grams_a: Dict[str, torch.Tensor], grams_b: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Pairwise Gram distance, shape (N_a, N_b): Σ_layers mean |G_a − G_b| (same as the training Gram loss)."""
    total = 0.0
    for name in grams_a:
        a, b = grams_a[name].flatten(1).float(), grams_b[name].flatten(1).float()
        total = total + torch.cdist(a, b, p=1) / a.shape[1]
    return total


def fid_from_features(features_a: np.ndarray, features_b: np.ndarray) -> float:
    """Fréchet distance between two Gaussian fits of Inception features."""
    from scipy import linalg

    mu_a, mu_b = features_a.mean(0), features_b.mean(0)
    cov_a, cov_b = np.cov(features_a, rowvar=False), np.cov(features_b, rowvar=False)
    covmean = linalg.sqrtm(cov_a @ cov_b)               # (newer SciPy has no disp= argument)
    covmean = covmean[0] if isinstance(covmean, tuple) else covmean
    if not np.isfinite(covmean).all():
        offset = np.eye(cov_a.shape[0]) * 1e-6
        covmean = linalg.sqrtm((cov_a + offset) @ (cov_b + offset))
        covmean = covmean[0] if isinstance(covmean, tuple) else covmean
    return float(((mu_a - mu_b) ** 2).sum() + np.trace(cov_a + cov_b - 2 * covmean.real))


def kid_from_features(features_a: np.ndarray, features_b: np.ndarray, subsets: int = 100,
                      subset_size: int = 1000, seed: int = 0) -> Tuple[float, float]:
    """Unbiased KID (polynomial kernel, Bińkowski et al. 2018): mean and std over random subsets."""
    rng = np.random.default_rng(seed)
    size = min(subset_size, len(features_a), len(features_b))
    dim, values = features_a.shape[1], []
    for _ in range(subsets):
        x = features_a[rng.choice(len(features_a), size, replace=False)]
        y = features_b[rng.choice(len(features_b), size, replace=False)]
        k_xx, k_yy, k_xy = [(p @ q.T / dim + 1) ** 3 for p, q in ((x, x), (y, y), (x, y))]
        mmd = ((k_xx.sum() - np.trace(k_xx)) + (k_yy.sum() - np.trace(k_yy))) / (size * (size - 1)) \
            - 2 * k_xy.mean()
        values.append(mmd)
    return float(np.mean(values)), float(np.std(values))


class InceptionFeatures:
    """2048-d pool features: torch-fidelity's FID Inception (standard) if available, else torchvision's."""

    def __init__(self, device: torch.device):
        self.device = device
        try:
            from torchmetrics.image.fid import NoTrainInceptionV3
            self.net = NoTrainInceptionV3(name="inception-v3-compat", features_list=["2048"]).to(device).eval()
            self.standard, self.backbone = True, "torch-fidelity InceptionV3 (standard FID weights)"
        except Exception as error:  # noqa: BLE001  (torchmetrics or torch-fidelity missing)
            import torchvision
            print(f"[warn] standard FID Inception unavailable ({error}); using torchvision InceptionV3. "
                  "FID values are then comparable within this study only.", flush=True)
            net = torchvision.models.inception_v3(weights=torchvision.models.Inception_V3_Weights.IMAGENET1K_V1)
            net.fc = torch.nn.Identity()
            self.net = net.to(device).eval()
            self.standard, self.backbone = False, "torchvision InceptionV3 IMAGENET1K_V1 (non-standard)"

    @torch.no_grad()
    def __call__(self, images_uint8: torch.Tensor, batch: int = 64) -> np.ndarray:
        out = []
        for start in range(0, len(images_uint8), batch):
            x = images_uint8[start:start + batch].to(self.device)
            if self.standard:
                features = self.net(x)                      # uint8 in, resizes to 299 internally
            else:
                x = F.interpolate(x.float() / 255, size=299, mode="bilinear", align_corners=False, antialias=True)
                x = (x - common.IMNET_MEAN.to(x.device)) / common.IMNET_STD.to(x.device)
                features = self.net(x)
            out.append(features.reshape(len(x), -1).double().cpu())
        return torch.cat(out).numpy()


def build_lpips(device: torch.device) -> Tuple[Callable, str]:
    """Per-image LPIPS (AlexNet) on images in [-1, 1]: the lpips package, else torchmetrics."""
    try:
        import lpips
        net = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        return (lambda a, b: net(a, b).flatten()), "lpips package, AlexNet"
    except ImportError:
        pass
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    metric = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=False).to(device)

    def score(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        values = torch.stack([metric(a[i:i + 1], b[i:i + 1]).reshape(()) for i in range(len(a))])
        metric.reset()
        return values

    return score, "torchmetrics LPIPS, AlexNet"


# ─────────────────────────────────────────────────────────────────────────────
# Data and model
# ─────────────────────────────────────────────────────────────────────────────
class LatentSet:
    """Cached SD latents of one input set (WikiArt split or MS-COCO), shaped for a run's configuration."""

    def __init__(self, data: dict, cfg: argparse.Namespace, tokens: torch.Tensor, pooled: torch.Tensor,
                 device: torch.device):
        self.ids = list(data["image_ids"])
        self.source = data[cfg.source].float()
        channels = SKETCH_CHANNELS[cfg.sketch_cond]
        self.sketch = torch.cat([data[name].float() for name in channels], 1) if channels else None
        self.tokens, self.pooled, self.device = tokens, pooled, device
        self.sigma = float(cfg.source_noise)

    def batch(self, index: torch.Tensor, classes: torch.Tensor, seed: int) -> dict:
        """z0 (sketch latent + σ·noise with a fixed seed), sketch channels and the prompts of `classes`."""
        z0 = self.source[index].to(self.device)
        if self.sigma > 0:
            noise = torch.randn(z0.shape, generator=torch.Generator().manual_seed(seed))
            z0 = z0 + self.sigma * noise.to(self.device)
        sketch = None if self.sketch is None else self.sketch[index].to(self.device)
        classes = classes.to(self.device)
        return {"z0": z0, "sketch": sketch, "tokens": self.tokens[classes].float(),
                "pooled": self.pooled[classes].float()}


def load_model(run: str, checkpoint: str, device: torch.device, latent_size: int = 64):
    """EMA weights of a run + its configuration (Stage 2a runs and fine-tunes alike)."""
    run_dir = common.EXPERIMENT_DIR / run
    path = run_dir / "checkpoints" / checkpoint
    if not path.exists():
        available = sorted(p.name for p in (run_dir / "checkpoints").glob("*.pt")) if run_dir.exists() else []
        raise FileNotFoundError(f"{path} not found; available: {available or 'none (run folder missing?)'}")
    state = torch.load(path, map_location=device, weights_only=False)
    if "ema" not in state:
        raise KeyError(f"{path} has no 'ema' weights")
    config = state.get("config") or json.loads((run_dir / "config.json").read_text())
    defaults = {"source": "detail", "sketch_cond": "basic+detail", "source_noise": 0.0, "no_text": False}
    cfg = argparse.Namespace(**{**defaults, **config})
    sketch_channels = 4 * len(SKETCH_CHANNELS[cfg.sketch_cond])
    model = tsf.SketchFlowDiT(sketch_channels=sketch_channels, latent_size=latent_size, patch=cfg.patch, dim=cfg.hidden,
                              depth=cfg.depth, heads=cfg.heads).to(device)
    model.load_state_dict(state["ema"])
    return model.eval(), cfg, state.get("step")


def load_gray_bank(paths: List[Path], cache_file: Optional[Path], size: int = EVAL_SIZE) -> torch.Tensor:
    """uint8 (N, 1, size, size) grayscale images (sketches), optionally cached."""
    from PIL import Image

    if cache_file is not None and cache_file.exists():
        bank = torch.load(cache_file)
        if bank.shape[0] == len(paths):
            return bank

    def load(path: Path) -> torch.Tensor:
        image = Image.open(path).convert("L").resize((size, size), Image.LANCZOS)
        return torch.from_numpy(np.asarray(image).copy())[None]

    with ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 4)) as pool:
        bank = torch.stack(list(pool.map(load, paths)))
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        torch.save(bank, cache_file)
    return bank


def load_rgb_bank(paths: List[Path], size: int = EVAL_SIZE) -> torch.Tensor:
    """uint8 (N, 3, size, size) RGB images."""
    from PIL import Image

    def load(path: Path) -> torch.Tensor:
        image = Image.open(path).convert("RGB").resize((size, size), Image.LANCZOS)
        return torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1)

    with ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 4)) as pool:
        return torch.stack(list(pool.map(load, paths)))


def save_pngs(images_uint8: torch.Tensor, names: List[str], folder: Path) -> None:
    """Write uint8 (N, 3, H, W) images as PNGs (threaded)."""
    from PIL import Image

    folder.mkdir(parents=True, exist_ok=True)

    def save(item):
        image, name = item
        Image.fromarray(image.permute(1, 2, 0).numpy()).save(folder / f"{name}.png")

    with ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 4)) as pool:
        list(pool.map(save, zip(images_uint8, names)))


def save_strip(columns: List[torch.Tensor], path: Path) -> None:
    """Grid: rows = samples, columns = the given uint8 image stacks (same length)."""
    from torchvision.utils import save_image

    rows = torch.stack([c if c.shape[1] == 3 else c.expand(-1, 3, -1, -1) for c in columns], 1).flatten(0, 1)
    save_image(rows.float() / 255, path, nrow=len(columns), padding=2)


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────
class Suite:
    """Shared state: frozen networks, metric models, prompts, reference banks."""

    def __init__(self, args: argparse.Namespace, device: torch.device, frozen=None):
        self.args, self.device = args, device
        self.use_bf16 = device.type == "cuda" and not args.no_bf16
        self.frozen = frozen or common.load_frozen(device)
        self.inception = InceptionFeatures(device)
        self.lpips, self.lpips_name = build_lpips(device)
        clip_cache = torch.load(common.LATENT_DIR / "clip_text.pt", map_location="cpu", weights_only=False)
        self.prompts = list(clip_cache["prompts"])
        self.tokens = clip_cache["tokens"].to(device)
        self.pooled = clip_cache["pooled"].to(device)
        with self.autocast():
            self.text_e = common.clip_text(self.frozen, self.prompts, device)
        names = [common.split_prompt(p) for p in self.prompts]
        self.artist_names = sorted({artist for artist, _ in names})
        self.artist_of_class = torch.tensor([self.artist_names.index(a) for a, _ in names])
        self.style_of_class = [style for _, style in names]

    def autocast(self):
        """bf16 autocast on GPU, no-op otherwise."""
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16)

    @torch.no_grad()
    def generate(self, model, cfg, latent_set: LatentSet, index: torch.Tensor, classes: torch.Tensor,
                 seed_base: int) -> torch.Tensor:
        """Generated images (uint8, EVAL_SIZE) for inputs `index` under prompt classes `classes`."""
        out = []
        for start in range(0, len(index), self.args.batch):
            batch = latent_set.batch(index[start:start + self.args.batch], classes[start:start + self.args.batch],
                                     seed_base + start)
            latents = tsf.sample_euler(model, batch, self.args.nfe, self.args.gamma, self.use_bf16,
                                       no_text=bool(cfg.no_text))
            with self.autocast():
                images = common.decode(self.frozen, latents).float()
            images = F.interpolate(images, size=EVAL_SIZE, mode="bilinear", align_corners=False, antialias=True)
            out.append(to_uint8(images))
        return torch.cat(out)

    @torch.no_grad()
    def image_metrics(self, outputs: torch.Tensor, references: torch.Tensor, sketches: torch.Tensor,
                      classes: torch.Tensor) -> Dict[str, np.ndarray]:
        """Per-image LPIPS / SSIM vs `references`, sketch SSIM, CLIP score vs the class prompt, CLIP content."""
        rows = {k: [] for k in ("lpips", "ssim", "ssim_sketch", "ssim_sketch_ref", "clip_score", "clip_content")}
        for start in range(0, len(outputs), self.args.batch):
            sl = slice(start, start + self.args.batch)
            out_m11 = to_m11(outputs[sl].to(self.device))
            ref_m11 = to_m11(references[sl].to(self.device))
            sketch = sketches[sl].to(self.device).float() / 255
            rows["lpips"].append(self.lpips(out_m11, ref_m11).float().cpu())
            rows["ssim"].append(ssim((out_m11 + 1) / 2, (ref_m11 + 1) / 2).cpu())
            rows["ssim_sketch"].append(ssim(edge_map(out_m11), sketch).cpu())
            rows["ssim_sketch_ref"].append(ssim(edge_map(ref_m11), sketch).cpu())
            with self.autocast():
                e_out = common.clip_image(self.frozen, out_m11).float()
                e_ref = common.clip_image(self.frozen, ref_m11).float()
            rows["clip_score"].append(100 * (e_out * self.text_e[classes[sl].to(self.device)]).sum(-1).cpu())
            rows["clip_content"].append(100 * (e_out * e_ref).sum(-1).cpu())
        return {k: torch.cat(v).numpy() for k, v in rows.items()}

    @torch.no_grad()
    def gram_to(self, outputs: torch.Tensor, reference_grams_of: Callable[[int], Dict[str, torch.Tensor]],
                keys: List[int]) -> np.ndarray:
        """Mean Gram distance of each output to the reference set selected by keys[i]."""
        values = []
        for start in range(0, len(outputs), self.args.batch):
            sl = slice(start, start + self.args.batch)
            with self.autocast():
                grams = gram_matrices(self.frozen, to_m11(outputs[sl].to(self.device)))
            for i, key in enumerate(keys[sl]):
                single = {name: g[i:i + 1] for name, g in grams.items()}
                values.append(gram_distance(single, reference_grams_of(key)).mean().item())
        return np.array(values)

    @torch.no_grad()
    def gram_paired(self, outputs: torch.Tensor, references: torch.Tensor) -> np.ndarray:
        """Gram distance of each output to its own reference image (same index)."""
        values = []
        for start in range(0, len(outputs), self.args.batch):
            sl = slice(start, start + self.args.batch)
            with self.autocast():
                g_out = gram_matrices(self.frozen, to_m11(outputs[sl].to(self.device)))
                g_ref = gram_matrices(self.frozen, to_m11(references[sl].to(self.device)))
            values.append(sum((g_out[k] - g_ref[k]).abs().flatten(1).mean(1) for k in g_out).float().cpu())
        return torch.cat(values).numpy()

    def real_features(self, name: str, images_uint8: torch.Tensor) -> np.ndarray:
        """Inception features of a fixed real image set, cached per backbone."""
        tag = "std" if self.inception.standard else "tv"
        cache_file = METRIC_CACHE / f"inception_{tag}_{name}.npy"
        if cache_file.exists():
            features = np.load(cache_file)
            if len(features) == len(images_uint8):
                return features
        features = self.inception(images_uint8)
        METRIC_CACHE.mkdir(parents=True, exist_ok=True)
        np.save(cache_file, features)
        return features


def evaluate_recon(suite: Suite, model, cfg, out_dir: Path) -> Dict[str, float]:
    """Setting 1: WikiArt pairs of one split (test by default) with their own prompts."""
    import pandas as pd

    args = suite.args
    split = args.recon_split
    data = torch.load(common.LATENT_DIR / f"{split}.pt", map_location="cpu", weights_only=False)
    count = len(data["image_ids"]) if not args.limit else min(args.limit, len(data["image_ids"]))
    ids = list(data["image_ids"])
    real = common.build_pixel_bank(split, ids, size=EVAL_SIZE)
    sketches = load_gray_bank([common.DATA_DIR / split / i / "sketch_detail.png" for i in ids],
                              common.CACHE_DIR / f"sketch_detail_{split}_{EVAL_SIZE}.pt")
    latent_set = LatentSet(data, cfg, suite.tokens, suite.pooled, suite.device)
    index = torch.arange(count)
    classes = data["prompt_index"][:count].long()
    started = time.time()
    outputs = suite.generate(model, cfg, latent_set, index, classes, seed_base=args.seed * 1_000_003)
    print(f"  recon: generated {count} images in {(time.time() - started) / 60:.1f} min", flush=True)

    metrics = suite.image_metrics(outputs, real[:count], sketches[:count], classes)
    metrics["gram"] = suite.gram_paired(outputs, real[:count])
    features_out = suite.inception(outputs)
    features_real = suite.real_features(f"wikiart_{split}_{len(real)}", real) if count == len(real) \
        else suite.inception(real[:count])
    fid = fid_from_features(features_out, features_real)
    kid, kid_std = kid_from_features(features_out, features_real)

    table = pd.DataFrame({"image_id": ids[:count], "prompt": [suite.prompts[c] for c in classes.tolist()],
                          **{k: v for k, v in metrics.items() if k != "clip_content"},
                          "clip_to_target": metrics["clip_content"]})
    table.to_csv(out_dir / "recon_per_image.csv", index=False)
    if not args.no_save_images:
        save_pngs(outputs, ids[:count], out_dir / "images" / "recon")
    shown = min(8, count)
    save_strip([real[:shown], sketches[:shown], outputs[:shown]], out_dir / "samples_recon.png")
    summary = {"n": count, "split": split, "fid": fid, "kid_x1000": 1000 * kid, "kid_std_x1000": 1000 * kid_std}
    summary.update({k: float(np.mean(v)) for k, v in metrics.items() if k != "clip_content"})
    summary["clip_to_target"] = float(np.mean(metrics["clip_content"]))
    return summary


def choose_targets(suite: Suite, train_prompt_index: torch.Tensor) -> List[int]:
    """Per style, the prompt class (artist) with the most training paintings: 10 target classes."""
    counts = torch.bincount(train_prompt_index.long(), minlength=len(suite.prompts))
    best: Dict[str, int] = {}
    for cls, style in enumerate(suite.style_of_class):
        if style not in best or counts[cls] > counts[best[style]]:
            best[style] = cls
    return sorted(best.values(), key=lambda c: suite.style_of_class[c])


def evaluate_style(suite: Suite, model, cfg, out_dir: Path) -> Dict[str, float]:
    """Setting 2: style transfer of WikiArt test paintings and MS-COCO photos to 10 target artists."""
    import pandas as pd

    args, device = suite.args, suite.device
    train = torch.load(common.LATENT_DIR / "train.pt", map_location="cpu", weights_only=False)
    train_ids, train_classes = list(train["image_ids"]), train["prompt_index"].long()
    del train
    targets = choose_targets(suite, train_classes)
    train_pix = common.build_pixel_bank("train", train_ids, size=EVAL_SIZE)
    with suite.autocast():
        train_e = common.clip_bank(suite.frozen, train_pix, "train", device, suite.use_bf16)
    train_artist = suite.artist_of_class[train_classes]
    centroid = F.normalize(torch.zeros(len(suite.artist_names), train_e.shape[1], device=device)
                           .index_add_(0, train_artist.to(device), train_e.float()), dim=-1)

    rng = np.random.default_rng(args.seed + 7)
    ref_index = {c: torch.from_numpy(rng.choice(np.where(train_classes.numpy() == c)[0],
                                                size=min(args.gram_refs, int((train_classes == c).sum())),
                                                replace=False)) for c in targets}
    ref_grams: Dict[int, Dict[str, torch.Tensor]] = {}
    for c in targets:
        with suite.autocast():
            ref_grams[c] = gram_matrices(suite.frozen, to_m11(train_pix[ref_index[c]].to(device)))

    domains = []
    test = torch.load(common.LATENT_DIR / "test.pt", map_location="cpu", weights_only=False)
    n_wiki = args.style_wikiart if not args.limit else min(args.limit, args.style_wikiart)
    pick = torch.randperm(len(test["image_ids"]), generator=torch.Generator().manual_seed(1234))[:n_wiki]
    test_ids = list(test["image_ids"])
    test_pix = common.build_pixel_bank("test", test_ids, size=EVAL_SIZE)
    test_sk = load_gray_bank([common.DATA_DIR / "test" / i / "sketch_detail.png" for i in test_ids],
                             common.CACHE_DIR / f"sketch_detail_test_{EVAL_SIZE}.pt")
    source_artist = suite.artist_of_class[test["prompt_index"].long()]
    domains.append(("wikiart", LatentSet(test, cfg, suite.tokens, suite.pooled, device), pick,
                    test_pix, test_sk, [test_ids[i] for i in range(len(test_ids))], source_artist))

    coco_file = COCO_DIR / "latents" / "mscoco.pt"
    if coco_file.exists():
        coco = torch.load(coco_file, map_location="cpu", weights_only=False)
        usable = torch.where(torch.as_tensor(coco.get("usable", torch.ones(len(coco["image_ids"])))).bool())[0]
        n_coco = args.style_coco if not args.limit else min(args.limit, args.style_coco)
        usable = usable[:n_coco]
        coco_ids = list(coco["image_ids"])
        coco_pix = load_rgb_bank([COCO_DIR / "images" / f"{i}.png" for i in coco_ids])
        coco_sk = load_gray_bank([COCO_DIR / "sketch_detail" / f"{i}.png" for i in coco_ids], None)
        domains.append(("coco", LatentSet(coco, cfg, suite.tokens, suite.pooled, device), usable,
                        coco_pix, coco_sk, coco_ids, torch.full((len(coco_ids),), -1)))
    else:
        print(f"[warn] {coco_file} missing: style setting uses WikiArt inputs only", flush=True)

    tables, all_outputs, all_targets = [], [], []
    for d_index, (name, latent_set, inputs, pix, sk, ids, src_artist) in enumerate(domains):
        pairs = [(int(i), c) for i in inputs.tolist() for c in targets
                 if int(src_artist[i]) != int(suite.artist_of_class[c])]
        index = torch.tensor([p[0] for p in pairs])
        classes = torch.tensor([p[1] for p in pairs])
        started = time.time()
        outputs = suite.generate(model, cfg, latent_set, index, classes,
                                 seed_base=args.seed * 1_000_003 + (d_index + 1) * 10_000_000)
        print(f"  style/{name}: generated {len(pairs)} images in {(time.time() - started) / 60:.1f} min", flush=True)
        metrics = suite.image_metrics(outputs, pix[index], sk[index], classes)
        metrics["gram_style"] = suite.gram_to(outputs, lambda c: ref_grams[c], classes.tolist())
        with suite.autocast():
            e_out = torch.cat([common.clip_image(suite.frozen, to_m11(outputs[s:s + args.batch].to(device))).float()
                               for s in range(0, len(outputs), args.batch)])
        predicted = (e_out @ centroid.T).argmax(1).cpu()
        metrics["artist_acc"] = (predicted == suite.artist_of_class[classes]).float().numpy()
        names = [f"{name}__{ids[i]}__c{c}" for i, c in pairs]
        tables.append(pd.DataFrame({
            "domain": name, "input_id": [ids[i] for i, _ in pairs], "target_prompt": [suite.prompts[c] for c in classes],
            "clip_score": metrics["clip_score"], "clip_content": metrics["clip_content"],
            "lpips_content": metrics["lpips"], "ssim_content": metrics["ssim"], "ssim_sketch": metrics["ssim_sketch"],
            "ssim_sketch_ref": metrics["ssim_sketch_ref"], "gram_style": metrics["gram_style"],
            "artist_acc": metrics["artist_acc"]}))
        if not args.no_save_images:
            save_pngs(outputs, names, out_dir / "images" / "style")
        first = [k for k, (i, _) in enumerate(pairs) if i == pairs[0][0]][:len(targets)]
        save_strip([pix[index[first]], outputs[first]], out_dir / f"samples_style_{name}.png")
        all_outputs.append(outputs)
        all_targets.append(classes)

    table = pd.concat(tables, ignore_index=True)
    table.to_csv(out_dir / "style_per_image.csv", index=False)
    outputs, classes = torch.cat(all_outputs), torch.cat(all_targets)
    features_out = suite.inception(outputs)
    reference = torch.cat([torch.where(train_classes == c)[0] for c in targets])
    features_ref = suite.real_features(f"train_targets_{'-'.join(map(str, targets))}_{len(reference)}",
                                       train_pix[reference])
    ref_classes = train_classes[reference].numpy()
    kid_per_artist = []
    for c in targets:
        mine, theirs = features_out[(classes == c).numpy()], features_ref[ref_classes == c]
        if len(mine) > 1 and len(theirs) > 1:
            kid_per_artist.append(kid_from_features(mine, theirs, subsets=50)[0])
    summary = {"n": len(table), "targets": [suite.prompts[c] for c in targets],
               "fid": fid_from_features(features_out, features_ref),
               "kid_x1000": 1000 * kid_from_features(features_out, features_ref)[0],
               "kid_per_artist_x1000": 1000 * float(np.mean(kid_per_artist)) if kid_per_artist else float("nan")}
    numeric = [c for c in table.columns if c not in ("domain", "input_id", "target_prompt")]
    summary.update({k: float(table[k].mean()) for k in numeric})
    for name, group in table.groupby("domain"):
        summary.update({f"{name}_{k}": float(group[k].mean()) for k in
                        ("clip_score", "clip_content", "lpips_content", "gram_style", "artist_acc")})
    return summary


def aggregate() -> None:
    """Collect every results/eval_suite/<label>/summary.json into one table (CSV + Markdown)."""
    import pandas as pd

    rows = []
    for path in sorted(RESULTS_DIR.glob("*/summary.json")):
        s = json.loads(path.read_text())
        row = {"label": s["label"], "run": s["run"], "checkpoint": s["checkpoint"], "step": s.get("step"),
               "gamma": s["gamma"], "nfe": s["nfe"]}
        for setting in ("recon", "style"):
            for key, value in s.get(setting, {}).items():
                if isinstance(value, (int, float)):
                    row[f"{setting}_{key}"] = value
        rows.append(row)
    if not rows:
        print(f"No summary.json under {RESULTS_DIR}")
        return
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_DIR / "summary_table.csv", index=False)
    main = ["label", "recon_fid", "recon_kid_x1000", "recon_lpips", "recon_ssim", "recon_ssim_sketch",
            "recon_clip_score", "recon_gram", "style_fid", "style_kid_per_artist_x1000", "style_clip_score",
            "style_artist_acc", "style_clip_content", "style_lpips_content", "style_ssim_sketch", "style_gram_style"]
    shown = table[[c for c in main if c in table.columns]]
    lines = ["| " + " | ".join(shown.columns) + " |", "|" + "---|" * len(shown.columns)]
    for _, r in shown.iterrows():
        lines.append("| " + " | ".join(f"{v:.4g}" if isinstance(v, float) else str(v) for v in r) + " |")
    (RESULTS_DIR / "summary_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWrote {RESULTS_DIR / 'summary_table.csv'} and summary_table.md")


def check(device: torch.device) -> None:
    """Report packages, data files and metric weights (downloads the metric weights once)."""
    for name in ("torchmetrics", "torch_fidelity", "lpips", "scipy", "pandas", "diffusers", "transformers"):
        try:
            module = __import__(name)
            print(f"  ok       {name} {getattr(module, '__version__', '')}")
        except ImportError:
            print(f"  missing  {name}")
    for path in (common.LATENT_DIR / "test.pt", common.LATENT_DIR / "train.pt", common.LATENT_DIR / "clip_text.pt",
                 COCO_DIR / "latents" / "mscoco.pt", common.CACHE_DIR / "pixels_train_256.pt"):
        print(f"  {'ok     ' if path.exists() else 'missing'}  {path}")
    print(f"  Inception: {InceptionFeatures(device).backbone}")
    print(f"  LPIPS:     {build_lpips(device)[1]}")
    for run in ("main_b2_noise", "main_b2", "abl_notext", "abl_nosketch", "abl_detail", "abl_patch4",
                "abl_sigma05", "abl_small", "e2ft_D010"):
        folder = common.EXPERIMENT_DIR / run / "checkpoints"
        print(f"  {run:14s} {sorted(p.name for p in folder.glob('ema_*.pt')) if folder.exists() else 'missing'}")


def main(argv=None, frozen=None) -> None:
    """Evaluate one run (or aggregate / check)."""
    args = parse_args(argv)
    if args.aggregate:
        aggregate()
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.check:
        check(device)
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out_dir = RESULTS_DIR / args.label
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    latent_size = torch.load(common.LATENT_DIR / "test.pt", map_location="cpu", weights_only=False)["painting"].shape[-1]
    model, cfg, step = load_model(args.run, args.checkpoint, device, latent_size)
    suite = Suite(args, device, frozen)
    print(f"Evaluating {args.run}/{args.checkpoint} (step {step}) as '{args.label}': γ {args.gamma}, "
          f"{args.nfe} steps, settings {args.settings}; Inception: {suite.inception.backbone}; "
          f"LPIPS: {suite.lpips_name}", flush=True)
    summary = {"label": args.label, "run": args.run, "checkpoint": args.checkpoint, "step": step,
               "gamma": args.gamma, "nfe": args.nfe, "seed": args.seed, "eval_size": EVAL_SIZE,
               "inception": suite.inception.backbone, "lpips": suite.lpips_name,
               "config": {k: getattr(cfg, k, None) for k in ("source", "sketch_cond", "source_noise", "no_text",
                                                            "depth", "hidden", "patch")}}
    if "recon" in args.settings:
        summary["recon"] = evaluate_recon(suite, model, cfg, out_dir)
        print("  RECON " + json.dumps({k: round(v, 4) for k, v in summary["recon"].items()
                                       if isinstance(v, float)}), flush=True)
    if "style" in args.settings:
        summary["style"] = evaluate_style(suite, model, cfg, out_dir)
        print("  STYLE " + json.dumps({k: round(v, 4) for k, v in summary["style"].items()
                                       if isinstance(v, float)}), flush=True)
    summary["minutes"] = (time.time() - started) / 60
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Done in {summary['minutes']:.1f} min → {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
