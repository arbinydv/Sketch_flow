"""Prompt probe + CLIP t-SNE: code shared by the E2 and E7 notebooks in 06_evaluation/.

One model × 2 inputs (1 MS-COCO photo, 1 WikiArt test painting) × 8 prompts (4 artist-only, 4 genre-only) = 16 outputs.
Outputs, 10 real paintings per artist and the 2 original inputs are embedded with the CLIP ViT-L/14 image encoder,
reduced to 2-D with t-SNE and compared by cosine similarity. Each run saves its results to
results/prompt_probe/<run>_seed<seed>/, so a later notebook can put E2 and E7 on one joint map.

    from sketchflow import probe
    inputs = probe.pick_inputs(pipe, seed=276297)
    outputs, records = probe.generate(pipe, inputs, probe.prompts(), gamma=3.0, nfe=25, seed=276297, image_dir=...)
"""
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from . import paths
from .preprocess import centre_crop_resize, is_usable

ARTISTS: Dict[str, str] = {"Pablo Picasso": "pablo-picasso", "Jackson Pollock": "jackson-pollock",
                           "Vincent van Gogh": "vincent-van-gogh", "Paul Cézanne": "paul-cezanne"}  # name → WikiArt slug
GENRES: List[str] = ["Cubism", "Symbolism", "Impressionism", "Baroque"]   # art movements (WikiArt "styles")
ARTIST_PROMPT = "a painting by {}"
GENRE_PROMPT = "a {} painting"
COLOURS = dict(zip(list(ARTISTS) + GENRES,
                   ["#2563eb", "#dc2626", "#d97706", "#16a34a", "#7c3aed", "#78350f", "#db2777", "#0891b2"]))
PROBE_DIR = paths.RESULTS_DIR / "prompt_probe"
REFERENCE_DIR = PROBE_DIR / "references"
RAW_DIR = paths.DATA_DIR / "wikiart_raw"


def prompts() -> List[Tuple[str, str, str]]:
    """(kind, label, prompt) for the 4 artist-only and 4 genre-only prompts."""
    return ([("artist", name, ARTIST_PROMPT.format(name)) for name in ARTISTS]
            + [("genre", genre, GENRE_PROMPT.format(genre)) for genre in GENRES])


def run_dir(run_name: str, seed: int) -> Path:
    """Fixed results folder of one run, so the other model's notebook can find it."""
    return PROBE_DIR / f"{run_name}_seed{seed}"


# inputs
def pick_inputs(pipe, seed: int) -> List[Tuple[str, object]]:
    """1 MS-COCO photo + 1 WikiArt test painting: donut + Konchalovsky painting used in E5 ablation studies"""
    rng = np.random.default_rng(seed)
    coco_all = pipe.load_mscoco()
    usable = [k for k, item in enumerate(coco_all) if item.usable] or list(range(len(coco_all)))
    coco_item = coco_all[int(rng.choice(usable, size=1, replace=False)[0])]
    n_test = len(torch.load(paths.WIKIART_LATENT_DIR / "test.pt", map_location="cpu", weights_only=False)["image_ids"])
    wiki_item = pipe.load_wikiart("test", rng.choice(n_test, size=1, replace=False).tolist())[0]
    return [("MS-COCO", coco_item), ("WikiArt", wiki_item)]


# generation
def generate(pipe, inputs, prompt_list, gamma: float, nfe: int, seed: int,
             image_dir: Optional[Path] = None) -> Tuple[torch.Tensor, List[Dict]]:
    """Each input × every prompt with the same sketch and noise (one noise seed per input) → (N, 3, 512, 512) + records."""
    images, records = [], []
    for r, (source, item) in enumerate(inputs):
        outputs = pipe.stylize(item, [p for _, _, p in prompt_list], gamma=gamma, nfe=nfe, seed=seed * 1000 + r)
        for (kind, label, prompt), image in zip(prompt_list, outputs):
            file = f"{source}_{kind}_{label.replace(' ', '-')}.png"
            if image_dir is not None:
                image_dir.mkdir(parents=True, exist_ok=True)
                Image.fromarray(to_uint8(image)).save(image_dir / file)
            images.append(image)
            records.append({"group": "output", "source": source, "input_id": item.name, "kind": kind,
                            "label": label, "prompt": prompt, "file": file})
    return torch.stack(images), records


def to_uint8(image: torch.Tensor) -> np.ndarray:
    """(3, H, W) in [0, 1] → H×W×3 uint8."""
    return (image.permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype(np.uint8)


def as_tensor(arrays: Sequence[np.ndarray]) -> torch.Tensor:
    """H×W×3 uint8 arrays → (N, 3, H, W) in [0, 1]."""
    return torch.stack([torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float() / 255 for a in arrays])


def save_grid(inputs, outputs: torch.Tensor, prompt_list, path: Path, title: str) -> None:
    """Rows = inputs; columns = original, detail sketch, 4 artist-only, 4 genre-only."""
    import matplotlib.pyplot as plt

    n_cols = 2 + len(prompt_list)
    fig, axes = plt.subplots(len(inputs), n_cols, figsize=(1.9 * n_cols, 2.15 * len(inputs) + 0.8), squeeze=False)
    for r, (source, item) in enumerate(inputs):
        axes[r, 0].imshow(item.image)
        axes[r, 1].imshow(item.detail, cmap="gray", vmin=0, vmax=255)
        axes[r, 0].set_ylabel(f"{source}\n{item.name[:22]}", fontsize=7)
        for j, (kind, label, _) in enumerate(prompt_list):
            axes[r, 2 + j].imshow(outputs[r * len(prompt_list) + j].permute(1, 2, 0).numpy())
            if r == 0:
                axes[r, 2 + j].set_title(f"{kind} only\n{label}", fontsize=8, color=COLOURS[label])
        for axis in axes[r]:
            axis.set_xticks([]); axis.set_yticks([])
    axes[0, 0].set_title("original input", fontsize=8)
    axes[0, 1].set_title("detail sketch\n(flow start)", fontsize=8)
    fig.suptitle(title, fontsize=10)
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=100); plt.show(); plt.close(fig)


# reference paintings (built once, shared by every run)
def _training_split(file: Path) -> str:
    image_id = f"{file.parent.name}__{file.stem}"
    return next((s for s in ("train", "val", "test") if (paths.WIKIART_DIR / s / image_id).exists()), "-")


def references(clip, n_per_artist: int = 10, seed: int = 42, folder: Path = REFERENCE_DIR) -> Dict:
    """n random usable paintings per artist from data/wikiart_raw (any style folder) + their CLIP features.
    Cached in `folder` (PNG crops, references.csv, features.pt), so E2 and E7 use the identical set."""
    cache = folder / f"features_n{n_per_artist}_seed{seed}.pt"
    if cache.exists():
        data = torch.load(cache, weights_only=False)
        data["images"] = [np.asarray(Image.open(folder / row["slug"] / row["file"]).convert("RGB")) for row in data["rows"]]
        return data
    rng = np.random.default_rng(seed)
    style_dirs = sorted(d for d in RAW_DIR.iterdir() if d.is_dir())
    rows, images = [], []
    for name, slug in ARTISTS.items():
        files = sorted(f for d in style_dirs for f in d.glob(f"{slug}_*.jpg"))
        chosen = []
        for k in rng.permutation(len(files)):
            if is_usable(files[k]):
                chosen.append(files[k])
            if len(chosen) == n_per_artist:
                break
        if len(chosen) < n_per_artist:
            print(f"warning: only {len(chosen)} usable paintings for {name}")
        (folder / slug).mkdir(parents=True, exist_ok=True)
        for file in sorted(chosen):
            image = centre_crop_resize(file)
            image.save(folder / slug / f"{file.stem}.png")
            images.append(np.asarray(image))
            rows.append({"artist": name, "slug": slug, "style_folder": file.parent.name, "file": f"{file.stem}.png",
                         "in_subset": _training_split(file)})
    features = clip.image_features(as_tensor(images))
    pd.DataFrame(rows).to_csv(folder / "references.csv", index=False)
    torch.save({"rows": rows, "features": features}, cache)
    return {"rows": rows, "features": features, "images": images}


def show_references(refs: Dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    n = max(sum(r["artist"] == a for r in refs["rows"]) for a in ARTISTS)
    fig, axes = plt.subplots(len(ARTISTS), n, figsize=(1.3 * n, 1.45 * len(ARTISTS)), squeeze=False)
    for axis in axes.flat:
        axis.axis("off")
    for r, name in enumerate(ARTISTS):
        for c, image in enumerate([img for img, row in zip(refs["images"], refs["rows"]) if row["artist"] == name]):
            axes[r, c].imshow(image)
        axes[r, 0].text(-0.08, 0.5, name, transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=9)
    fig.suptitle(f"Original paintings: {n} per artist (WikiArt)", fontsize=10)
    plt.tight_layout(rect=(0.08, 0, 1, 0.95))
    fig.savefig(path, dpi=90); plt.show(); plt.close(fig)


# one table of embedded points
def point_table(run_label: str, records: List[Dict], output_features: torch.Tensor, inputs, input_features: torch.Tensor,
                refs: Dict) -> Tuple[pd.DataFrame, torch.Tensor]:
    """Outputs of one run + original inputs + original paintings → (table, features) in the same row order."""
    rows = [{**r, "run": run_label} for r in records]
    rows += [{"group": "input", "run": "-", "source": s, "input_id": i.name, "kind": "input", "label": s, "prompt": "-",
              "file": i.name} for s, i in inputs]
    rows += [{"group": "painting", "run": "-", "source": "-", "input_id": "-", "kind": "painting", "label": r["artist"],
              "prompt": "-", "file": r["file"]} for r in refs["rows"]]
    return pd.DataFrame(rows), torch.cat([output_features, input_features, refs["features"]])


def save_run(folder: Path, table: pd.DataFrame, features: torch.Tensor) -> None:
    table.to_csv(folder / "points.csv", index=False)
    torch.save({"table": table.to_dict("records"), "features": features}, folder / "clip_features.pt")


def load_run(folder: Path) -> Optional[Tuple[pd.DataFrame, torch.Tensor]]:
    file = folder / "clip_features.pt"
    if not file.exists():
        return None
    data = torch.load(file, weights_only=False)
    return pd.DataFrame(data["table"]), data["features"]


# t-SNE map
def tsne_2d(features: torch.Tensor, perplexity: int = 15, seed: int = 0) -> Tuple[np.ndarray, int]:
    from sklearn.manifold import TSNE

    perplexity = int(min(perplexity, (len(features) - 1) // 3))
    xy = TSNE(n_components=2, perplexity=perplexity, metric="cosine", init="pca", random_state=seed).fit_transform(
        features.numpy())
    return xy, perplexity


def draw_map(axis, table: pd.DataFrame, run_label: str, faded_runs: Sequence[str] = ()) -> None:
    """★ original paintings (artist colour), ● artist-only and ■ genre-only outputs (filled = from the COCO photo,
    hollow = from the WikiArt painting), ✖ original inputs. Outputs of `faded_runs` are drawn as grey dots."""
    paintings, inputs = table[table.group == "painting"], table[table.group == "input"]
    outputs = table[table.group == "output"]
    faded = outputs[outputs.run.isin(faded_runs)]
    if len(faded):
        axis.scatter(faded.x, faded.y, s=16, c="0.85", label="other model's outputs", zorder=1)
    for name in ARTISTS:
        sel = paintings[paintings.label == name]
        axis.scatter(sel.x, sel.y, s=120, marker="*", c=COLOURS[name], edgecolors="black", linewidths=0.4, zorder=3,
                     label=f"Original painting · {name}")
    mine = outputs[outputs.run == run_label]
    for kind, label, _ in prompts():
        for source, filled in (("MS-COCO", True), ("WikiArt", False)):
            sel = mine[(mine.label == label) & (mine.source == source)]
            axis.scatter(sel.x, sel.y, s=60, marker="o" if kind == "artist" else "s", linewidths=1.6, zorder=2,
                         facecolors=COLOURS[label] if filled else "white", edgecolors=COLOURS[label],
                         label=f"{kind}-only output · {label}" if filled else None)
    axis.scatter(inputs.x, inputs.y, s=110, marker="X", c="black", zorder=4, label="Original input")
    for _, row in inputs.iterrows():
        axis.annotate(row.source, (row.x, row.y), xytext=(5, 5), textcoords="offset points", fontsize=8)
    axis.set_xticks([]); axis.set_yticks([])


def save_map(table: pd.DataFrame, panels: Sequence[Tuple[str, Sequence[str]]], title: str, path: Path) -> None:
    """One panel per (run_label, faded_runs) with a shared legend."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(panels), figsize=(7.2 * len(panels), 6.6), squeeze=False)
    for axis, (run_label, faded) in zip(axes[0], panels):
        draw_map(axis, table, run_label, faded)
        axis.set_title(f"{run_label} · filled = from COCO photo, hollow = from WikiArt painting", fontsize=9)
    handles, labels = axes[0, -1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center right", fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=10)
    plt.tight_layout(rect=(0, 0, 0.8 if len(panels) > 1 else 0.68, 0.95))
    fig.savefig(path, dpi=110); plt.show(); plt.close(fig)


# ── similarity to the original paintings and to the original input ( input is stylized image from E2 and E7)
def similarity(table: pd.DataFrame, features: torch.Tensor) -> pd.DataFrame:
    """Per output: cosine to each artist's centroid (mean of its 10 paintings), the nearest artist, and the cosine
    to its own original input."""
    names = list(ARTISTS)
    is_painting = (table.group == "painting").to_numpy()
    centroids = F.normalize(torch.stack([features[is_painting & (table.label == n).to_numpy()].mean(0) for n in names]),
                            dim=-1)
    input_index = {(row.source): i for i, row in table[table.group == "input"].iterrows()}
    rows = []
    for i, row in table[table.group == "output"].iterrows():
        sims = (features[i] @ centroids.T).numpy()
        rows.append({"run": row.run, "source": row.source, "kind": row.kind, "label": row.label,
                     **{f"sim_{n}": float(s) for n, s in zip(names, sims)}, "nearest_artist": names[int(sims.argmax())],
                     "sim_to_original_input": float(features[i] @ features[input_index[row.source]])})
    return pd.DataFrame(rows)


def save_heatmaps(sim: pd.DataFrame, run_labels: Sequence[str], path: Path) -> None:
    """Rows = prompts, columns = artists' original paintings; one panel per run × input. Yellow = closest artist."""
    import matplotlib.pyplot as plt

    names = list(ARTISTS)
    cols = [f"sim_{n}" for n in names]
    lo, hi = sim[cols].to_numpy().min(), sim[cols].to_numpy().max()
    panels = [(r, s) for r in run_labels for s in ("MS-COCO", "WikiArt")]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 4.3), squeeze=False)
    order = [label for _, label, _ in prompts()]
    for axis, (run_label, source) in zip(axes[0], panels):
        table = sim[(sim.run == run_label) & (sim.source == source)].set_index("label").reindex(order)[cols].to_numpy()
        axis.imshow(table, cmap="viridis", vmin=lo, vmax=hi)
        for (y, x), value in np.ndenumerate(table):
            best = x == table[y].argmax()
            axis.text(x, y, f"{value:.3f}", ha="center", va="center", fontsize=7,
                      color="#fde047" if best else "white", fontweight="bold" if best else "normal")
        axis.set_xticks(range(len(names)), [n.split()[-1] for n in names], fontsize=8)
        axis.set_yticks(range(len(order)), [f"{'A' if k == 'artist' else 'G'}: {l}" for k, l, _ in prompts()], fontsize=8)
        axis.axhline(len(ARTISTS) - 0.5, color="white", linewidth=2)
        axis.set_title(f"{run_label} · {source} input", fontsize=9)
    fig.suptitle("CLIP cosine similarity: each output (rows) vs the original paintings of each artist (columns); "
                 "yellow = closest artist", fontsize=9)
    plt.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=110); plt.show(); plt.close(fig)


def summary(sim: pd.DataFrame) -> pd.DataFrame:
    """Per run × input: artist-only hit rate (chance 25 %), mean similarity to the original input and to the closest
    artist, and the spread across the 8 prompts (how much the prompt changes the output)."""
    cols = [f"sim_{n}" for n in ARTISTS]
    out = []
    for (run, source), group in sim.groupby(["run", "source"]):
        artist_rows = group[group.kind == "artist"]
        out.append({"run": run, "input": source,
                    "artist-only hit %": round(100 * (artist_rows.nearest_artist == artist_rows.label).mean()),
                    "sim to original input": round(group.sim_to_original_input.mean(), 3),
                    "sim to closest artist": round(group[cols].max(axis=1).mean(), 3),
                    "spread across prompts": round(group[cols].to_numpy().std(axis=0).mean(), 4)})
    return pd.DataFrame(out)
