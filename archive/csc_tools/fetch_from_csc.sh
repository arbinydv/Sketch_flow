#!/usr/bin/env bash
# Download what local inference needs from CSC Roihu into <repo>/local_scratch (run on your laptop).
#
#   bash tools/fetch_from_csc.sh                    # E2 (main_b2_noise) + prompts + AniLines weights
#   bash tools/fetch_from_csc.sh abl_small abl_notext
#
# First, once per run, on CSC:  python tools/export_ema.py <run>   (makes the ~320 MB .light.pt file)
# Needs ssh access to Roihu (ssh key set up for your CSC user).
set -euo pipefail

CSC_USER="${CSC_USER:?set CSC_USER to your CSC username}"
CSC_HOST="${CSC_HOST:-roihu-cpu.csc.fi}"
CSC_SCRATCH="/scratch/project_2009907/sketch_flow"
CSC_PROJAPPL="/projappl/project_2009907/sketch_flow"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
LOCAL_SCRATCH="${SKETCHFLOW_SCRATCH:-$REPO/local_scratch}"
RUNS=("${@:-main_b2_noise}")
REMOTE="$CSC_USER@$CSC_HOST"

mkdir -p "$LOCAL_SCRATCH/data/wikiart_sketch/latents"
echo "→ prompt embeddings (clip_text.pt) and WikiArt test latents"
rsync -avh --progress "$REMOTE:$CSC_SCRATCH/data/wikiart_sketch/latents/clip_text.pt" \
    "$REMOTE:$CSC_SCRATCH/data/wikiart_sketch/latents/test.pt" "$LOCAL_SCRATCH/data/wikiart_sketch/latents/"

for run in "${RUNS[@]}"; do
    echo "→ $run (light EMA checkpoint, saved locally as ema_0100000.pt)"
    mkdir -p "$LOCAL_SCRATCH/experiments/$run/checkpoints"
    rsync -avh --progress "$REMOTE:$CSC_SCRATCH/experiments/$run/checkpoints/ema_0100000.light.pt" \
        "$LOCAL_SCRATCH/experiments/$run/checkpoints/ema_0100000.pt"
done

echo "→ AniLines code + weights (not in git)"
mkdir -p "$REPO/01_sketch_extraction/aniLines_sketch"
rsync -avh --progress --exclude ".git" \
    "$REMOTE:$CSC_PROJAPPL/01_sketch_extraction/aniLines_sketch/AniLines-Anime-Lineart-Extractor" \
    "$REPO/01_sketch_extraction/aniLines_sketch/"

echo "→ optional: MS-COCO pool (comment out if not needed)"
rsync -avh --progress "$REMOTE:$CSC_SCRATCH/data/mscoco_sketch" "$LOCAL_SCRATCH/data/" || true
echo "Done. Local data root: $LOCAL_SCRATCH"
