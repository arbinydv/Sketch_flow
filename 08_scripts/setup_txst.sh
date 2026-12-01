#!/bin/bash
# One-time setup of the published TxST model (Liu et al., "Name Your Style", arXiv 2202.13562)
# as an external baseline, using the weights ALREADY on scratch. Run on a LOGIN node (internet, no GPU):
#
#   bash /projappl/project_2009907/sketch_flow/08_scripts/setup_txst.sh
#
# What it does
#   code    : git clone https://github.com/Holmes-Alan/TxST  ->  /projappl/project_2009907/sketch_flow/03_models/external/TxST
#   weights : found under /scratch/project_2009907/sketch_flow/baselines/weights/txst/ (wikiart_all.ckpt,
#             wikiart_subset.ckpt, texture.ckpt, vgg_normalised.pth) and symlinked into the code folder
#             (models/*.ckpt, pretrained_models/vgg_normalised.pth); nothing is downloaded or copied
#   python  : ftfy, regex, einops and pytorch-lightning WITHOUT dependencies (keeps the module's torch
#             untouched), all into ~/.local. The authors' modified CLIP is NOT pip-installed (its setup.py
#             needs pkg_resources, gone from new setuptools); it is imported from TxST/lib/CLIP instead.
#   CLIP    : ViT-B/32 weights pre-downloaded to ~/.cache/clip (compute nodes may have no internet)
# Other weight folder: TXST_WEIGHTS=/path/to/folder bash setup_txst.sh
set -euo pipefail

PYTORCH_MODULE="${PYTORCH_MODULE:-python-pytorch}"
EXTERNAL_CODE=/projappl/project_2009907/sketch_flow/03_models/external
TXST_DIR="${EXTERNAL_CODE}/TxST"
TXST_WEIGHTS="${TXST_WEIGHTS:-/scratch/project_2009907/sketch_flow/baselines/weights/txst}"

module purge
module load "${PYTORCH_MODULE}"
mkdir -p "${EXTERNAL_CODE}"

echo "── 1/4 code"
if [[ ! -d "${TXST_DIR}/.git" ]]; then
    git clone --depth 1 https://github.com/Holmes-Alan/TxST.git "${TXST_DIR}"
else
    echo "   already cloned: ${TXST_DIR}"
fi

echo "── 2/4 python packages (user site, no torch upgrade)"
python -m pip install --user --quiet ftfy regex einops
python -m pip install --user --quiet --no-deps pytorch-lightning lightning-utilities torchmetrics

echo "── 3/4 link the existing weights from ${TXST_WEIGHTS}"
find_one() {   # $1 file name -> its path under TXST_WEIGHTS (error if missing)
    local found
    found="$(find "${TXST_WEIGHTS}" -name "$1" -type f | head -n 1)"
    [[ -n "${found}" ]] || { echo "ERROR: $1 not found under ${TXST_WEIGHTS}"; exit 1; }
    echo "${found}"
}
if [[ -d "${TXST_DIR}/models" && ! -L "${TXST_DIR}/models" ]]; then
    mv "${TXST_DIR}/models" "${TXST_DIR}/models_repo"          # keep the repo's readme
fi
rm -f "${TXST_DIR}/models" && mkdir -p "${TXST_DIR}/models" "${TXST_DIR}/pretrained_models"
for ckpt in wikiart_all.ckpt wikiart_subset.ckpt texture.ckpt; do
    ln -sfn "$(find_one "${ckpt}")" "${TXST_DIR}/models/${ckpt}"
done
ln -sfn "$(find_one vgg_normalised.pth)" "${TXST_DIR}/pretrained_models/vgg_normalised.pth"
ls -l "${TXST_DIR}/models" "${TXST_DIR}/pretrained_models/vgg_normalised.pth"

echo "── 4/4 pkg_resources stand-in, CLIP ViT-B/32 weights + import test"
# The authors' CLIP does `from pkg_resources import packaging` only to compare torch versions;
# new setuptools no longer ships pkg_resources, so a minimal stand-in is placed next to the code.
mkdir -p "${TXST_DIR}/lib/compat"
cat > "${TXST_DIR}/lib/compat/pkg_resources.py" <<'PYEOF'
"""Minimal stand-in for pkg_resources: OpenAI CLIP only uses pkg_resources.packaging.version."""
import packaging
import packaging.version  # noqa: F401  (makes packaging.version available as an attribute)
PYEOF
python - <<EOF
import sys
sys.path.insert(0, "${TXST_DIR}")
sys.path.insert(0, "${TXST_DIR}/lib/CLIP")    # the authors' modified CLIP, used without installing
sys.path.append("${TXST_DIR}/lib/compat")     # pkg_resources stand-in (only used if the real one is absent)
import clip
assert "lib/CLIP" in clip.__file__, f"wrong clip package: {clip.__file__}"
clip.load("ViT-B/32", device="cpu")          # caches to ~/.cache/clip
import model_define                           # TxST model definition imports cleanly
print("TxST ready:", "${TXST_DIR}")
EOF