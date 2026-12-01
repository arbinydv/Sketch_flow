#!/bin/bash
# =============================================================================
# setup_anilines.sh
# Clone the AniLines repository and download its two pretrained models.
#
# Run ONCE on a Roihu LOGIN node:
#   bash /projappl/project_2009907/sketch_flow/01_sketch_extraction/aniLines_sketch/setup_anilines.sh
#
# Result:
#   aniLines_sketch/
#   └── AniLines-Anime-Lineart-Extractor/
#       └── weights/  basic.pth  detail.pth  SHA256SUMS
# =============================================================================
set -euo pipefail

ANILINES_DIR="${ANILINES_DIR:-$(cd "$(dirname "$0")" && pwd)}"
REPO_URL="https://github.com/zhenglinpan/AniLines-Anime-Lineart-Extractor.git"
REPO_DIR="${ANILINES_DIR}/AniLines-Anime-Lineart-Extractor"
WEIGHTS_DIR="${REPO_DIR}/weights"

# Google Drive file IDs from the AniLines README.
BASIC_DRIVE_ID="14Bp8mbQAbiR1rQrEsFp-uNdOou8hoCFr"
DETAIL_DRIVE_ID="12U1Mwlonoipk2Yvr12mNaFB30foy420o"

# --- 1. Clone the repository -------------------------------------------------
if [ -d "${REPO_DIR}/.git" ]; then
    echo "[1/3] Repository already present: ${REPO_DIR}"
else
    echo "[1/3] Cloning AniLines into ${REPO_DIR}"
    git clone --depth 1 "${REPO_URL}" "${REPO_DIR}"
fi
git -C "${REPO_DIR}" rev-parse HEAD > "${ANILINES_DIR}/anilines_commit.txt"
echo "      commit: $(cat "${ANILINES_DIR}/anilines_commit.txt")"

# --- 2. Make sure gdown (Google Drive downloader) is available ---------------
if ! python3 -c "import gdown" 2>/dev/null; then
    echo "[2/3] Installing gdown (user site-packages)"
    python3 -m pip install --user --quiet gdown
else
    echo "[2/3] gdown already installed"
fi

# --- 3. Download the pretrained weights ---------------------------------------
mkdir -p "${WEIGHTS_DIR}"

download_weight () {
    local mode="$1"
    local drive_id="$2"
    local output_file="${WEIGHTS_DIR}/${mode}.pth"
    if [ -s "${output_file}" ]; then
        echo "      ${mode}.pth already downloaded"
        return
    fi
    echo "      downloading ${mode}.pth"
    # A failed download is reported by the size check below, with manual instructions.
    python3 -c "import gdown; gdown.download(id='${drive_id}', output='${output_file}', quiet=False)" \
        || echo "      WARNING: automatic download of ${mode}.pth failed"
}

echo "[3/3] Downloading pretrained weights into ${WEIGHTS_DIR}"
download_weight basic  "${BASIC_DRIVE_ID}"
download_weight detail "${DETAIL_DRIVE_ID}"

# Sanity check: each checkpoint is ~70 MB; anything under 1 MB is an HTML error page.
for mode in basic detail; do
    weight_file="${WEIGHTS_DIR}/${mode}.pth"
    if [ ! -f "${weight_file}" ] || [ "$(stat -c %s "${weight_file}")" -lt 1000000 ]; then
        echo "ERROR: ${weight_file} is missing or broken."
        echo "       Download it in a browser and upload it to ${WEIGHTS_DIR}:"
        echo "       basic : https://drive.google.com/file/d/${BASIC_DRIVE_ID}/view"
        echo "       detail: https://drive.google.com/file/d/${DETAIL_DRIVE_ID}/view"
        exit 1
    fi
done
(cd "${WEIGHTS_DIR}" && sha256sum basic.pth detail.pth > SHA256SUMS)

echo
echo "Done. Weights:"
ls -lh "${WEIGHTS_DIR}"/*.pth
