#!/bin/bash --login
#SBATCH --job-name=bl_smoke
#SBATCH --account=project_2009907
#SBATCH --partition=gputest
#SBATCH --gres=gpu:gh200:1
#SBATCH --time=00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=/scratch/project_2009907/sketch_flow/baselines/logs/%x_%j.out
#SBATCH --error=/scratch/project_2009907/sketch_flow/baselines/logs/%x_%j.err
#SBATCH --export=HOME,CSC_ENV_INIT_NON_INTERACTIVE=yes
# =============================================================================
# SketchFlow · smoke test of the baselines: one content image, one style (image or artist name) per method.
# Goal: find out which repos run unchanged on the GH200 python-pytorch module and which need small fixes.
#
#   mkdir -p /scratch/project_2009907/sketch_flow/baselines/logs
#   sbatch /projappl/project_2009907/sketch_flow/07_experiments/baselines/smoke_baselines.sh            # all
#   sbatch .../smoke_baselines.sh adain txst                                                           # some
#
# Methods: adain, wct (deep-transfer), artflow_adain, artflow_wct, txst.  DEADiff gets its own environment later.
# Results: /scratch/project_2009907/sketch_flow/baselines/smoke/<method>/  + one log per method + PASS/FAIL table.
# =============================================================================
set -uo pipefail
export SLURM_EXPORT_ENV=ALL
module purge
module load python-pytorch || { echo "cannot load python-pytorch"; exit 1; }
export PYTHONUNBUFFERED=1
export TORCH_HOME=/scratch/project_2009907/sketch_flow/hf_cache/torch

REPOS=/projappl/project_2009907/sketch_flow/07_experiments/baselines/repos
BASE=/scratch/project_2009907/sketch_flow/baselines
DATA=/scratch/project_2009907/sketch_flow/data/wikiart_sketch
OUT=$BASE/smoke
VENV=$BASE/venv_gpu                      # aarch64 venv on top of the module (extra small packages only)
mkdir -p "$OUT" "$BASE/logs"

METHODS=("$@")
[[ ${#METHODS[@]} -eq 0 ]] && METHODS=(adain wct artflow_adain artflow_wct txst)

echo "Job ${SLURM_JOB_ID:-local} on $(hostname) ($(uname -m)), $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"
python -c "import torch, torchvision; print('torch', torch.__version__, 'torchvision', torchvision.__version__, 'cuda', torch.cuda.is_available())"

# ── venv with the few extra packages the old repos import (TxST's CLIP needs ftfy + regex) ──
if [[ ! -x "$VENV/bin/python" ]]; then
    python -m venv --system-site-packages "$VENV"
fi
source "$VENV/bin/activate"
python -m pip install -q ftfy regex tqdm 2>&1 | tail -2

# ── one content image and one style image (WikiArt test set; style = a painting by another artist) ──
IN=$OUT/inputs; mkdir -p "$IN/content" "$IN/style"
if [[ ! -s "$IN/content/content.png" ]]; then
    ids=($(ls "$DATA/test" | head -400))
    cp "$DATA/test/${ids[0]}/original.png" "$IN/content/content.png"
    for id in "${ids[@]:1}"; do                       # first painting from a different movement
        if [[ "${id%%__*}" != "${ids[0]%%__*}" ]]; then cp "$DATA/test/$id/original.png" "$IN/style/style.png"; echo "style: $id"; break; fi
    done
    echo "content: ${ids[0]}"
fi
C=$IN/content/content.png; S=$IN/style/style.png

declare -A STATUS
run() {   # run <method> <workdir> <command...>; PASS if a new image appears in $OUT/<method>
    local m=$1 dir=$2; shift 2
    local log=$OUT/$m.log; rm -rf "$OUT/$m"; mkdir -p "$OUT/$m"
    echo -e "\n=== $m ===  ($dir)\n$*" | tee "$log"
    local t0=$(date +%s)
    ( cd "$dir" && timeout 300 "$@" ) >> "$log" 2>&1
    local rc=$? t=$(( $(date +%s) - t0 ))
    local n=$(find "$OUT/$m" -type f \( -name '*.png' -o -name '*.jpg' \) | wc -l)
    if [[ $rc -eq 0 && $n -gt 0 ]]; then STATUS[$m]="PASS  ($n image(s), ${t}s)"; else STATUS[$m]="FAIL  (exit $rc, $n images) -> see $log"; tail -15 "$log"; fi
}
want() { [[ " ${METHODS[*]} " == *" $1 "* ]]; }

# ── AdaIN (PyTorch port of the official model) ───────────────────────────────
want adain && run adain "$REPOS/pytorch-AdaIN" \
    python test.py --content "$C" --style "$S" --output "$OUT/adain" --content_size 512 --style_size 512

# ── WCT (deep-transfer) ──────────────────────────────────────────────────────
want wct && run wct "$REPOS/deep-transfer" \
    python main.py --content "$C" --style "$S" --outDir "$OUT/wct/" --alpha 0.6 --contentSize 512 --styleSize 512

# ── ArtFlow (AdaIN and WCT operators) ────────────────────────────────────────
want artflow_adain && run artflow_adain "$REPOS/ArtFlow" \
    python -u test.py --content_dir "$IN/content" --style_dir "$IN/style" --size 512 --n_flow 8 --n_block 2 \
        --operator adain --decoder experiments/ArtFlow-AdaIN/glow.pth --output "$OUT/artflow_adain"
want artflow_wct && run artflow_wct "$REPOS/ArtFlow" \
    python -u test.py --content_dir "$IN/content" --style_dir "$IN/style" --size 512 --n_flow 8 --n_block 2 \
        --operator wct --decoder experiments/ArtFlow-WCT/glow.pth --output "$OUT/artflow_wct"

# ── TxST (artist name as text; its modified CLIP is used from lib/CLIP) ──────
if want txst; then
    ARTIST=$(grep -i -m1 -E '^picasso$|pablo.?picasso' "$REPOS/TxST/wikiauthors.txt" 2>/dev/null || true)
    [[ -z "$ARTIST" ]] && ARTIST=vangogh
    echo "TxST artist text: $ARTIST"
    export PYTHONPATH="$REPOS/TxST/lib/CLIP:${PYTHONPATH:-}"
    run txst "$REPOS/TxST" bash -c "rm -rf output && mkdir -p output && python demo_edit_art_style.py --content '$C' --style '$ARTIST' && cp -v output/* '$OUT/txst/'"
fi

# ── summary ──────────────────────────────────────────────────────────────────
echo -e "\n================ SMOKE TEST SUMMARY ================"
for m in "${METHODS[@]}"; do printf '%-15s %s\n' "$m" "${STATUS[$m]:-not run}"; done
echo "Images: $OUT/<method>/   Logs: $OUT/<method>.log"
