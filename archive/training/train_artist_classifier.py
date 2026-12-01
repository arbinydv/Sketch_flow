"""Artist classifier for the deception rate (S4), trained on REAL WikiArt paintings only.

The deception rate (Sanakoyeu et al., 2018; also reported by TxST) is the share of stylised outputs that an artist
classifier assigns to the intended artist. The classifier never sees a generated image and is not used to train
SketchFlow, so it is a judge independent of CLIP (which Stage 2 uses in its losses).

Model   VGG-16 (ImageNet weights, torchvision), new 47-way head (one class per artist, as in TxST/AST: VGG-16).
Data    the SketchFlow WikiArt split: train (8 299) for training, val (1 049) for choosing the epoch, test (1 049)
        reported once as the real-painting reference ("ceiling" of the deception rate).
Input   full painting resized to 224 × 224 (style is a property of the whole image); training adds random resized
        crops (scale 0.6–1) and horizontal flips. Class-balanced loss (artists have 60–259 paintings).

Outputs /scratch/project_2009907/sketch_flow/experiments/artist_classifier_vgg16/
        best.pt (weights + artist names), history.csv, metrics.json (val/test accuracy, per-artist test accuracy)

Usage (GPU, ≈ 30–45 min; see 06_evaluation/run_deception.sh):
    python 04_training/train_artist_classifier.py
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

PROJAPPL = Path(os.environ.get("SKETCHFLOW_PROJAPPL", "/projappl/project_2009907/sketch_flow"))
sys.path.insert(0, str(PROJAPPL / "08_scripts"))
from sketchflow import paths  # noqa: E402
from sketchflow.encoders import split_prompt  # noqa: E402

OUT_DIR = paths.EXPERIMENT_DIR / "artist_classifier_vgg16"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def parse_args() -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr-backbone", type=float, default=2e-5)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def load_split(split: str, prompts: list) -> pd.DataFrame:
    """One row per painting of a split: file of the painting and its artist (from the training prompt)."""
    data = torch.load(paths.WIKIART_LATENT_DIR / f"{split}.pt", map_location="cpu", weights_only=False)
    frame = pd.DataFrame({"image_id": list(data["image_ids"]),
                          "prompt_index": torch.as_tensor(data["prompt_index"]).long().numpy()})
    frame["artist"] = [split_prompt(prompts[i])[0] for i in frame.prompt_index]
    frame["painting"] = [str(next((paths.WIKIART_DIR / split / i).glob("original.*"),
                                  paths.WIKIART_DIR / split / i / "original.png")) for i in frame.image_id]
    return frame


def build_transform(size: int, train: bool):
    """Training: random resized crop + flip; evaluation: the whole painting resized."""
    import torchvision.transforms as T
    normalise = [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if train:
        return T.Compose([T.RandomResizedCrop(size, scale=(0.6, 1.0), ratio=(0.8, 1.25)), T.RandomHorizontalFlip()]
                         + normalise)
    return T.Compose([T.Resize((size, size), antialias=True)] + normalise)


class PaintingDataset(Dataset):
    """Paintings with integer artist labels."""

    def __init__(self, frame: pd.DataFrame, labels: dict, transform):
        self.files, self.targets, self.transform = frame.painting.tolist(), frame.artist.map(labels).tolist(), transform

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int):
        return self.transform(Image.open(self.files[index]).convert("RGB")), self.targets[index]


def build_model(n_classes: int) -> nn.Module:
    """VGG-16 with ImageNet weights and a new last layer."""
    import torchvision
    model = torchvision.models.vgg16(weights=torchvision.models.VGG16_Weights.IMAGENET1K_V1)
    model.classifier[6] = nn.Linear(model.classifier[6].in_features, n_classes)
    return model


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple:
    """Accuracy and the per-sample predictions."""
    model.eval()
    predictions, targets = [], []
    for images, labels in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            predictions.append(model(images.to(device, non_blocking=True)).argmax(1).cpu())
        targets.append(labels)
    predictions, targets = torch.cat(predictions).numpy(), torch.cat(targets).numpy()
    return float((predictions == targets).mean()), predictions, targets


def main() -> None:
    """Train, choose the epoch on val, report test once."""
    args = parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    prompts = list(torch.load(paths.WIKIART_LATENT_DIR / "clip_text.pt", map_location="cpu", weights_only=False)["prompts"])
    splits = {name: load_split(name, prompts) for name in ("train", "val", "test")}
    artists = sorted(splits["train"].artist.unique())
    labels = {artist: k for k, artist in enumerate(artists)}
    print(f"{len(artists)} artists; train {len(splits['train'])}, val {len(splits['val'])}, test {len(splits['test'])}")

    loaders = {name: DataLoader(PaintingDataset(frame, labels, build_transform(args.size, name == "train")),
                                batch_size=args.batch_size, shuffle=name == "train", num_workers=args.workers,
                                pin_memory=True, drop_last=name == "train", persistent_workers=True)
               for name, frame in splits.items()}
    counts = splits["train"].artist.map(labels).value_counts().sort_index().to_numpy()
    class_weights = torch.tensor(counts.sum() / (len(counts) * counts), dtype=torch.float32, device=device)

    model = build_model(len(artists)).to(device)
    head = list(model.classifier[6].parameters())
    backbone = [p for p in model.parameters() if all(p is not h for h in head)]
    optimiser = torch.optim.AdamW([{"params": backbone, "lr": args.lr_backbone},
                                   {"params": head, "lr": args.lr_head}], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=args.epochs * len(loaders["train"]))
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)

    best, history, start = -1.0, [], time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for images, targets in loaders["train"]:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = criterion(model(images.to(device, non_blocking=True)), targets.to(device))
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step(); scheduler.step()
            losses.append(loss.item())
        val_acc, _, _ = evaluate(model, loaders["val"], device)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_acc": val_acc,
                        "minutes": (time.time() - start) / 60})
        print(f"epoch {epoch:2d} | loss {np.mean(losses):.3f} | val acc {100 * val_acc:.1f} % | "
              f"{(time.time() - start) / 60:.1f} min", flush=True)
        if val_acc > best:
            best = val_acc
            torch.save({"state_dict": model.state_dict(), "artists": artists, "epoch": epoch, "size": args.size,
                        "val_acc": val_acc, "arch": "vgg16"}, OUT_DIR / "best.pt")
    pd.DataFrame(history).to_csv(OUT_DIR / "history.csv", index=False)

    state = torch.load(OUT_DIR / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(state["state_dict"])
    test_acc, predictions, targets = evaluate(model, loaders["test"], device)
    per_artist = {artists[k]: float((predictions[targets == k] == k).mean()) for k in range(len(artists))
                  if (targets == k).any()}
    metrics = {"artists": len(artists), "best_epoch": state["epoch"], "val_acc": state["val_acc"], "test_acc": test_acc,
               "chance": 1 / len(artists), "per_artist_test_acc": per_artist,
               "train_minutes": (time.time() - start) / 60}
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(f"best epoch {state['epoch']}: val {100 * state['val_acc']:.1f} %, TEST (real paintings) {100 * test_acc:.1f} % "
          f"(chance {100 / len(artists):.1f} %) → {OUT_DIR}")


if __name__ == "__main__":
    main()
