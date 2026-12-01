"""Paint the SketchFlow test plan with the published TxST model (external baseline).

TxST (Liu et al., "Name Your Style", arXiv 2202.13562; code github.com/Holmes-Alan/TxST) is an
image-to-image, text-guided style transfer network. For every planned content image it is given
the ORIGINAL PAINTING the SketchFlow sketch was extracted from (TxST takes an image, not a sketch)
and the 10 artist names as style text ("albrecht durer", ... as in TxST's own artist list). The
outputs use the folder layout of 06_evaluation/09_compare_e2_t1.ipynb, so the notebook can judge
TxST with exactly the same rule as E2 and T1.

Inputs : results/prompt_following/plans/<split>_<n>_sketches.csv and <split>_artists.csv
         (written by notebook 09), TxST code + weights (08_scripts/setup_txst.sh)
Outputs: results/prompt_following/outputs/txst_<checkpoint>_g1_<split>/<image_id>__prompt<k>.png

Usage (GPU; see 06_evaluation/run_compare_txst.sh):
    python 05_inference/run_txst_baseline.py --split test --sketches-per-artist 10
"""
import argparse
import os
import sys
from pathlib import Path

import pandas as pd
import torch
from PIL import Image

PROJAPPL = Path(os.environ.get("SKETCHFLOW_PROJAPPL", "/projappl/project_2009907/sketch_flow"))
SCRATCH = Path(os.environ.get("SKETCHFLOW_SCRATCH", "/scratch/project_2009907/sketch_flow"))
TXST_DIR = PROJAPPL / "03_models" / "external" / "TxST"
RESULTS = SCRATCH / "results" / "prompt_following"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def parse_args() -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--sketches-per-artist", type=int, default=10)
    parser.add_argument("--checkpoint", default="wikiart_all", help="TxST weights: wikiart_all or wikiart_subset")
    parser.add_argument("--gamma-tag", default="1", help="must match the notebook's γ in the folder name")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def load_txst(checkpoint: str, device: torch.device) -> torch.nn.Module:
    """The authors' StyleTransfer module with their pretrained weights (code paths are relative)."""
    os.chdir(TXST_DIR)
    sys.path.insert(0, str(TXST_DIR))
    sys.path.insert(0, str(TXST_DIR / "lib" / "CLIP"))     # the authors' modified CLIP (not pip-installed)
    sys.path.append(str(TXST_DIR / "lib" / "compat"))     # pkg_resources stand-in (setup_txst.sh)
    from model_define import StyleTransfer  # noqa: E402  (TxST code)

    model = StyleTransfer()
    state = torch.load(TXST_DIR / "models" / f"{checkpoint}.ckpt", map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(state["state_dict"], strict=False)
    relevant_missing = [k for k in missing if not k.startswith("vgg_feat")]    # vgg_feat = training loss only
    if relevant_missing:
        raise RuntimeError(f"TxST weights incomplete, missing: {relevant_missing[:10]}")
    print(f"TxST {checkpoint}: loaded ({len(unexpected)} unused keys)")
    return model.to(device).eval()


def read_content(path: Path, size: int, device: torch.device) -> torch.Tensor:
    """Content image as in TxST's demo: resize to size × size, ImageNet normalisation."""
    import torchvision.transforms as transforms
    transform = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(),
                                    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return transform(Image.open(path).convert("RGB")).unsqueeze(0).to(device)


@torch.no_grad()
def stylise(model: torch.nn.Module, content: torch.Tensor, style_texts: list) -> torch.Tensor:
    """One content image × K style texts → (K, 3, H, W) in [0, 1], post-processed as TxST's demo."""
    import clip
    from torchvision.transforms.functional import adjust_contrast

    contents = content.repeat(len(style_texts), 1, 1, 1)
    content_features = model.encoder(contents)
    content_clip = model.text_editor.encode_img(contents)
    tokens = clip.tokenize(style_texts).to(content.device)
    text_clip = model.text_editor.forward(tokens)["raw_feat"].unsqueeze(1)
    styled = model.transform(content_clip["raw_feat"], text_clip, content_features)
    images = model.decoder(styled)
    mean = torch.tensor(IMAGENET_MEAN, device=images.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=images.device).view(1, 3, 1, 1)
    images = (images * std + mean).clamp(0, 1)
    return adjust_contrast(images, 1.5).clamp(0, 1).cpu()


def main() -> None:
    """Paint every planned content image with every artist name."""
    args = parse_args()
    plan_dir = RESULTS / "plans"
    sketches = pd.read_csv(plan_dir / f"{args.split}_{args.sketches_per_artist}_sketches.csv")
    artists = pd.read_csv(plan_dir / f"{args.split}_artists.csv").sort_values("index")
    style_texts = [name.lower() for name in artists.artist]          # TxST was trained on artist names
    out_dir = RESULTS / "outputs" / f"txst_{args.checkpoint}_g{args.gamma_tag}_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(sketches)} content images × {len(style_texts)} artists → {out_dir}")
    print("style texts:", style_texts)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_txst(args.checkpoint, device)
    for n, row in enumerate(sketches.itertuples(), 1):
        targets = [out_dir / f"{row.image_id}__prompt{k:02d}.png" for k in range(len(style_texts))]
        if all(t.exists() for t in targets):
            continue
        torch.manual_seed(args.seed + int(row.sketch_row))         # TxST's CLIP encoder uses a random crop
        images = stylise(model, read_content(Path(row.painting), args.size, device), style_texts)
        for image, target in zip(images, targets):
            array = (image.permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype("uint8")
            Image.fromarray(array).save(target)
        if n % 20 == 0 or n == len(sketches):
            print(f"  {n}/{len(sketches)} content images done", flush=True)
    print("done:", out_dir)


if __name__ == "__main__":
    main()