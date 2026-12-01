#!/bin/bash
# =============================================================================
# SketchFlow · download the comparison baselines (code + pretrained weights)
#
#   AdaIN    (Huang & Belongie 2017)  official xunhuang1995/AdaIN-style is Lua Torch7 (cannot run on Roihu):
#                                     cloned for reference; run with the PyTorch port naoto0804/pytorch-AdaIN
#   WCT      (Li et al. 2017)         sunshineatnoon/PytorchWCT + its encoder/decoder models (Google Drive)
#   ArtFlow  (An et al. 2021)         pkuanjie/ArtFlow + ArtFlow-AdaIN / -WCT weights (Google Drive)
#   TxST     (Liu et al. 2023)        Holmes-Alan/TxST + models.zip (wikiart_all.ckpt …) + VGG + CLIP weights
#   DEADiff  (Qi et al. 2024)         bytedance/DEADiff + qth/DEADiff weights (Hugging Face) into ./pretrained
#   CLIPStyler (Kwon & Ye 2022)       cyclomon/CLIPstyler (StyleNet U-Net, optimised per image) + CLIP ViT-B/32
#                                     (Hugging Face openai/clip-vit-base-patch32) + torchvision VGG-19 weights
#
# Run on the Roihu LOGIN node (needs internet, no GPU):
#   bash /projappl/project_2009907/sketch_flow/07_experiments/baselines/setup_baselines.sh          # everything
#   bash .../setup_baselines.sh adain artflow                                                     # only some
#
# Layout (projappl keeps code only; weights live in scratch and are symlinked into the repos):
#   code     /projappl/project_2009907/sketch_flow/07_experiments/baselines/repos/<method>/
#   weights  /scratch/project_2009907/sketch_flow/baselines/weights/<method>/
#   log      /scratch/project_2009907/sketch_flow/baselines/setup.log
# Every step is skipped when its files already exist, so the script can be re-run safely.
# =============================================================================
set -uo pipefail

CODE_ROOT=/projappl/project_2009907/sketch_flow/07_experiments/ablation_studies/external_models
WEIGHT_ROOT=/scratch/project_2009907/sketch_flow/baselines/weights
TOOLS_VENV=/scratch/project_2009907/sketch_flow/baselines/dl_venv     # gdown + huggingface_hub only
LOG=/scratch/project_2009907/sketch_flow/baselines/setup.log
mkdir -p "$CODE_ROOT" "$WEIGHT_ROOT" "$(dirname "$LOG")"
exec > >(tee -a "$LOG") 2>&1

STEPS=("$@")
[[ ${#STEPS[@]} -eq 0 ]] && STEPS=(tools adain wct artflow txst deadiff clipstyler)
want() { [[ " ${STEPS[*]} " == *" $1 "* ]]; }
say()  { echo -e "\n=== $(date '+%F %T') · $* ==="; }
ok()   { echo "  [ok] $*"; }
warn() { echo "  [!!] $*"; FAILED+=("$*"); }
FAILED=()

clone() {   # clone <url> <dir>: shallow clone once
    if [[ -d "$2/.git" ]]; then ok "$(basename "$2") already cloned"; return 0; fi
    git clone --depth 1 "$1" "$2" && ok "cloned $(basename "$2")" || warn "git clone failed: $1"
}

fetch() {   # fetch <url> <file>: download once, refuse HTML error pages
    if [[ -s "$2" ]]; then ok "$(basename "$2") present ($(du -h "$2" | cut -f1))"; return 0; fi
    curl -fL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2" && ok "downloaded $(basename "$2") ($(du -h "$2" | cut -f1))" \
        || { rm -f "$2.part"; warn "download failed: $1"; }
}

link() {    # link <target> <linkname>: symlink weights into a repo
    mkdir -p "$(dirname "$2")"
    ln -sfn "$1" "$2" && ok "linked $2 -> $1"
}

# ── 0. small download venv (keeps gdown/huggingface_hub out of ~/.local) ─────
if want tools || want wct || want artflow || want txst || want deadiff || want clipstyler; then
    say "download tools"
    if [[ ! -x "$TOOLS_VENV/bin/python" ]]; then
        python3 -m venv "$TOOLS_VENV" && "$TOOLS_VENV/bin/pip" install -q --upgrade pip gdown "huggingface_hub>=0.23" \
            && ok "venv with gdown + huggingface_hub" || warn "could not build $TOOLS_VENV"
    else
        ok "venv present"
    fi
    GDOWN="$TOOLS_VENV/bin/gdown"
    HFPY="$TOOLS_VENV/bin/python"
fi

# ── 1. AdaIN ─────────────────────────────────────────────────────────────────
if want adain; then
    say "AdaIN"
    clone https://github.com/xunhuang1995/AdaIN-style.git "$CODE_ROOT/AdaIN-style"        # official (Lua), reference
    clone https://github.com/naoto0804/pytorch-AdaIN.git "$CODE_ROOT/pytorch-AdaIN"       # PyTorch port we run
    W="$WEIGHT_ROOT/adain"; mkdir -p "$W"
    REL=https://github.com/naoto0804/pytorch-AdaIN/releases/download/v0.0.0
    fetch "$REL/vgg_normalised.pth" "$W/vgg_normalised.pth"
    fetch "$REL/decoder.pth"        "$W/decoder.pth"
    link "$W/vgg_normalised.pth" "$CODE_ROOT/pytorch-AdaIN/models/vgg_normalised.pth"
    link "$W/decoder.pth"        "$CODE_ROOT/pytorch-AdaIN/models/decoder.pth"
fi

# ── 2. WCT ───────────────────────────────────────────────────────────────────
if want wct; then
    say "WCT"
    clone https://github.com/sunshineatnoon/PytorchWCT.git "$CODE_ROOT/PytorchWCT"
    W="$WEIGHT_ROOT/wct"; mkdir -p "$W"
    if compgen -G "$W/models/*" > /dev/null; then
        ok "WCT models present"
    else
        "$GDOWN" --fuzzy "https://drive.google.com/file/d/1M5KBPfqrIUZqrBZf78CIxLrMUT4lD4t9/view" -O "$W/wct_models.zip" \
            && (cd "$W" && unzip -q -o wct_models.zip && rm -f wct_models.zip) && ok "WCT models unpacked" \
            || warn "WCT models: Drive download failed (quota?) – retry later or download by browser into $W/models"
        [[ -d "$W/models" ]] || { d=$(find "$W" -mindepth 1 -maxdepth 1 -type d | head -1); [[ -n "$d" ]] && mv "$d" "$W/models"; }
    fi
    # the repo ships a models/ folder: link each weight file into it
    for f in "$W"/models/*; do [[ -e "$f" ]] && link "$f" "$CODE_ROOT/PytorchWCT/models/$(basename "$f")"; done
    grep -n "load_lua" "$CODE_ROOT/PytorchWCT"/*.py > /dev/null 2>&1 \
        && echo "  note: PytorchWCT loads Lua .t7 models (load_lua, removed in modern PyTorch) – handled in the smoke test"
fi

# ── 3. ArtFlow ───────────────────────────────────────────────────────────────
if want artflow; then
    say "ArtFlow"
    clone https://github.com/pkuanjie/ArtFlow.git "$CODE_ROOT/ArtFlow"
    W="$WEIGHT_ROOT/artflow"; mkdir -p "$W"
    if compgen -G "$W/experiments/ArtFlow-AdaIN/*.pth" > /dev/null; then
        ok "ArtFlow weights present"
    else
        (cd "$W" && "$GDOWN" --folder "https://drive.google.com/drive/folders/1w2fHgSBYwjplfeCXI8eOGYpi69CpJBTE") \
            && ok "ArtFlow Drive folder downloaded" \
            || warn "ArtFlow weights: Drive download failed – retry later or download the 'experiments' folder by browser into $W"
        [[ -d "$W/experiments" ]] || { d=$(find "$W" -mindepth 1 -maxdepth 1 -type d | head -1); [[ -n "$d" ]] && mv "$d" "$W/experiments"; }
    fi
    link "$W/experiments" "$CODE_ROOT/ArtFlow/experiments"
fi

# ── 4. TxST ──────────────────────────────────────────────────────────────────
if want txst; then
    say "TxST"
    clone https://github.com/Holmes-Alan/TxST.git "$CODE_ROOT/TxST"
    W="$WEIGHT_ROOT/txst"; mkdir -p "$W/models" "$W/pretrained_models" "$W/clip"
    if [[ -s "$W/models/wikiart_all.ckpt" ]]; then
        ok "TxST checkpoints present"
    else
        "$GDOWN" --fuzzy "https://drive.google.com/file/d/1lQm5MGpPV1154MbtvGQDZlCMx2D8beHr/view" -O "$W/txst_models.zip" \
            && (cd "$W/models" && unzip -q -o ../txst_models.zip && rm -f ../txst_models.zip) && ok "TxST models unpacked" \
            || warn "TxST models: Drive download failed – retry later or download by browser into $W/models"
        # the zip may contain a top-level folder: flatten so wikiart_all.ckpt sits in models/
        f=$(find "$W/models" -name wikiart_all.ckpt | head -1); [[ -n "$f" && "$f" != "$W/models/wikiart_all.ckpt" ]] && mv "$(dirname "$f")"/* "$W/models/"
    fi
    if [[ -s "$W/pretrained_models/vgg_normalised.pth" ]]; then
        ok "TxST VGG present"
    else
        "$GDOWN" --fuzzy "https://drive.google.com/file/d/19ZbeHK2UxzzTNeDMcWfE1TbyFkBUurns/view" -O "$W/pretrained_models/vgg_normalised.pth" \
            && ok "TxST VGG downloaded" || warn "TxST VGG: Drive download failed"
    fi
    link "$W/models"            "$CODE_ROOT/TxST/models"
    link "$W/pretrained_models" "$CODE_ROOT/TxST/pretrained_models"
    # CLIP weights used by TxST (its bundled lib/CLIP downloads them on first use; GPU nodes may have no internet)
    CLIP_PY="$CODE_ROOT/TxST/lib/CLIP/clip/clip.py"
    if [[ -f "$CLIP_PY" ]]; then
        names=$(grep -rhoE "clip\.load\(['\"][^'\"]+['\"]" "$CODE_ROOT/TxST" --include=*.py | sed -E "s/clip\.load\(['\"]//; s/['\"]$//" | sort -u)
        [[ -z "$names" ]] && names="ViT-B/32"
        for n in $names; do
            url=$(grep -oE "\"$n\": \"https://[^\"]+\"" "$CLIP_PY" | sed -E 's/.*"(https:[^"]+)"/\1/')
            [[ -n "$url" ]] && fetch "$url" "$W/clip/$(basename "$url")" || warn "CLIP $n: no URL found in clip.py"
        done
        mkdir -p "$HOME/.cache"; [[ -e "$HOME/.cache/clip" ]] || link "$W/clip" "$HOME/.cache/clip"
    else
        warn "TxST lib/CLIP not found – check the clone"
    fi
fi

# ── 5. DEADiff ───────────────────────────────────────────────────────────────
if want deadiff; then
    say "DEADiff"
    clone https://github.com/bytedance/DEADiff.git "$CODE_ROOT/DEADiff"
    W="$WEIGHT_ROOT/deadiff"; mkdir -p "$W/pretrained"
    "$HFPY" - "$W/pretrained" <<'PY' && ok "qth/DEADiff snapshot in $W/pretrained" || warn "DEADiff weights: Hugging Face download failed"
import sys
from huggingface_hub import snapshot_download
snapshot_download("qth/DEADiff", local_dir=sys.argv[1])
PY
    ls -lh "$W/pretrained"
    link "$W/pretrained" "$CODE_ROOT/DEADiff/pretrained"
    echo "  note: DEADiff only ships Gradio apps (scripts/app.py) and needs LAVIS (BLIP-Diffusion) + PyTorch 2.0;"
    echo "        a batch script and its environment are set up in the smoke-test step."
fi

# ── 6. CLIPStyler ────────────────────────────────────────────────────────────
if want clipstyler; then
    say "CLIPStyler"
    clone https://github.com/cyclomon/CLIPstyler.git "$CODE_ROOT/CLIPstyler"
    [[ -f "$CODE_ROOT/CLIPstyler/StyleNet.py" ]] && ok "StyleNet.py present" || warn "CLIPstyler: StyleNet.py not found"
    # GPU nodes may have no internet: fill the shared caches now (same paths the jobs use)
    HF_CACHE=/scratch/project_2009907/sketch_flow/hf_cache
    "$HFPY" - "$HF_CACHE/hub" <<'PY' && ok "openai/clip-vit-base-patch32 cached" || warn "CLIP ViT-B/32: Hugging Face download failed"
import sys
from huggingface_hub import snapshot_download
snapshot_download("openai/clip-vit-base-patch32", cache_dir=sys.argv[1],
                  allow_patterns=["*.json", "*.txt", "*.safetensors"])
PY
    mkdir -p "$HF_CACHE/torch/hub/checkpoints"
    fetch https://download.pytorch.org/models/vgg19-dcbb9e9d.pth "$HF_CACHE/torch/hub/checkpoints/vgg19-dcbb9e9d.pth"
fi

# ── summary ──────────────────────────────────────────────────────────────────
say "summary"
du -sh "$WEIGHT_ROOT"/* 2>/dev/null
echo "code folders:"; ls -1 "$CODE_ROOT"
if [[ ${#FAILED[@]} -eq 0 ]]; then
    echo "All requested steps done."
else
    echo "Needs attention (${#FAILED[@]}):"; printf '  - %s\n' "${FAILED[@]}"
fi
