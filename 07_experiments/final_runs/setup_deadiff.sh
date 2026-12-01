#!/bin/bash --login
#SBATCH --job-name=deadiff_env
#SBATCH --account=project_2009907
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/scratch/project_2009907/sketch_flow/results/final_runs/logs/%x_%j.out
#SBATCH --error=/scratch/project_2009907/sketch_flow/results/final_runs/logs/%x_%j.err
#SBATCH --export=HOME,CSC_ENV_INIT_NON_INTERACTIVE=yes
# =============================================================================
# SketchFlow · DEADiff (Qi et al., CVPR 2024) environment for the 50 × 50 benchmark.
#
# DEADiff was released for PyTorch 2.0 / x86 with LAVIS, pytorch-lightning 1.8 and transformers 4.28. That stack does
# not exist for the GH200 (aarch64), so DEADiff runs on the module's modern PyTorch in a small venv:
#   * venv on top of python-pytorch (torch/torchvision from the module), transformers 4.46 pinned inside the venv
#   * LAVIS (blip-diffusion branch) installed WITHOUT its many dependencies; its package __init__ files are reduced
#     so that only the BLIP-2 Q-Former code DEADiff uses is imported (no datasets / video readers)
#   * DEADiff's one pytorch-lightning 1.x import is changed to the 2.x location (one line, same function)
#   * pytorch-lightning / lightning-fabric 2.5.5 (2.1.x calls pkg_resources.declare_namespace, removed in new setuptools)
#   * TORCH_DEVICE_BACKEND_AUTOLOAD=0: the module's torch otherwise auto-imports the module's `kernels` package, which
#     crashes against the older huggingface_hub that transformers 4.46 needs inside the venv
#   * fairscale is NOT built (its build hit that crash); LAVIS only uses fairscale's checkpoint_wrapper (activation
#     checkpointing = training memory saver), so a stub that returns the module unchanged gives identical inference
#   * LAVIS clip_vit_L.pth (public link returns 403) is rebuilt from the visual_encoder tensors inside deadiff_v1.ckpt;
#     DEADiff loads the full checkpoint over them afterwards, so the values are identical
#
#   1) LOGIN node (internet, large downloads: ControlNet-Canny 5.7 GB, BERT tokenizer, LAVIS CLIP-L vision weights):
#        bash /projappl/project_2009907/sketch_flow/07_experiments/final_runs/setup_deadiff.sh download
#   2) GPU node (builds the aarch64 venv, then imports DEADiff and paints one test image):
#        sbatch /projappl/project_2009907/sketch_flow/07_experiments/final_runs/setup_deadiff.sh env
#   3) Benchmark (one array task per style), see the end of this file.
# =============================================================================
set -uo pipefail
MODE="${1:-env}"
REPO=/projappl/project_2009907/sketch_flow/07_experiments/baselines/repos/DEADiff
BASE=/scratch/project_2009907/sketch_flow/baselines
W="${BASE}/weights/deadiff/pretrained"
VENV="${BASE}/venv_deadiff"
HF=/scratch/project_2009907/sketch_flow/hf_cache
TORCH_CK="${HF}/torch/hub/checkpoints"
mkdir -p "${W}" "${TORCH_CK}"
ok()   { echo "  [ok] $*"; }
fail() { echo "  [!!] $*"; exit 1; }

if [[ "${MODE}" == "download" ]]; then
    echo "== DEADiff downloads (login node)"
    [[ -s "${W}/deadiff_v1.ckpt" ]] && ok "deadiff_v1.ckpt present ($(du -h "${W}/deadiff_v1.ckpt" | cut -f1))" \
        || fail "deadiff_v1.ckpt missing in ${W} – run setup_baselines.sh deadiff first"
    DL="${BASE}/dl_venv/bin/python"
    [[ -x "${DL}" ]] || fail "download venv ${BASE}/dl_venv missing – run setup_baselines.sh tools"
    "${DL}" - "${W}" "${HF}/hub" <<'PY' || fail "Hugging Face download failed"
import shutil, sys
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download
weights, cache = Path(sys.argv[1]), sys.argv[2]
target = weights / "control_sd15_canny.pth"
if not target.exists():
    shutil.copy(hf_hub_download("lllyasviel/ControlNet", "models/control_sd15_canny.pth", cache_dir=cache), target)
print("  [ok] control_sd15_canny.pth")
snapshot_download("bert-base-uncased", cache_dir=cache, allow_patterns=["*.json", "*.txt"])
print("  [ok] bert-base-uncased tokenizer")
snapshot_download("openai/clip-vit-large-patch14", cache_dir=cache, allow_patterns=["*.json", "*.txt", "*.safetensors"])
print("  [ok] openai/clip-vit-large-patch14 (SD 1.5 text encoder)")
PY
    URL=https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/clip_vit_L.pth
    [[ -s "${TORCH_CK}/clip_vit_L.pth" ]] || curl -fL --retry 3 -o "${TORCH_CK}/clip_vit_L.pth" "${URL}" \
        || fail "LAVIS clip_vit_L.pth download failed"
    ok "LAVIS clip_vit_L.pth ($(du -h "${TORCH_CK}/clip_vit_L.pth" | cut -f1))"
    ln -sfn "${W}" "${REPO}/pretrained" && ok "linked ${REPO}/pretrained → ${W}"
    ls -lh "${W}"
    echo "Next: sbatch $0 env"
    exit 0
fi

# ── env: build the venv on the GPU node (aarch64) ───────────────────────────
module purge
module load python-pytorch || fail "could not load python-pytorch"
export HF_HOME="${HF}" TORCH_HOME="${HF}/torch" PYTHONUNBUFFERED=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
echo "== DEADiff venv on $(hostname) ($(uname -m)) · $(python -c 'import torch; print("torch", torch.__version__)')"
[[ -x "${VENV}/bin/python" ]] || python -m venv --system-site-packages "${VENV}" || fail "venv"
PIP="${VENV}/bin/python -m pip install --quiet"
${PIP} --upgrade pip
${PIP} "transformers==4.46.3" omegaconf einops ftfy regex iopath opencv-python-headless || fail "pip (main)"
${PIP} --no-deps "pytorch-lightning==2.5.5" "lightning-fabric==2.5.5" lightning-utilities torchmetrics "kornia==0.6.12" "timm==0.9.16" || fail "pip (no-deps)"
${PIP} --no-deps "git+https://github.com/openai/CLIP.git" || fail "pip openai CLIP"
${PIP} --no-deps "git+https://github.com/salesforce/LAVIS.git@20230801-blip-diffusion-edit" || fail "pip LAVIS"

SITE=$("${VENV}/bin/python" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
mkdir -p "${SITE}/fairscale/nn/checkpoint"
touch "${SITE}/fairscale/__init__.py" "${SITE}/fairscale/nn/__init__.py" "${SITE}/fairscale/nn/checkpoint/__init__.py"
cat > "${SITE}/fairscale/nn/checkpoint/checkpoint_activations.py" <<'PY'
"""Stub for DEADiff inference: activation checkpointing only saves training memory, so the module is returned as is."""


def checkpoint_wrapper(module, *args, **kwargs):
    """Return the module unchanged (no activation checkpointing at inference)."""
    return module
PY
ok "fairscale stub (checkpoint_wrapper) in ${SITE}"

"${VENV}/bin/python" -c "import torch, transformers, huggingface_hub as h; print('  [ok] venv imports: torch', torch.__version__, '| transformers', transformers.__version__, '| huggingface_hub', h.__version__, '| cuda', torch.cuda.is_available())" \
    || fail "torch/transformers import in the venv failed (paste the traceback)"

# LAVIS clip_vit_L.pth: rebuild from the DEADiff checkpoint if missing or a stub (< 1 MB)
CLIP_L="${TORCH_CK}/clip_vit_L.pth"
if [[ ! -s "${CLIP_L}" || $(stat -c %s "${CLIP_L}") -lt 1000000 ]]; then
    rm -f "${CLIP_L}"
    "${VENV}/bin/python" - "${W}/deadiff_v1.ckpt" "${CLIP_L}" <<'PY' || fail "could not rebuild clip_vit_L.pth"
import sys
from collections import defaultdict
import torch
ckpt, target = sys.argv[1], sys.argv[2]
state = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=False)["state_dict"]
branches = defaultdict(dict)
for key, value in state.items():
    if "visual_encoder." in key:
        prefix, rest = key.split("visual_encoder.", 1)
        branches[prefix][rest] = value
prefix = sorted(branches)[0]
encoder = {k: v.clone() for k, v in branches[prefix].items()}
assert "positional_embedding" in encoder and len(encoder) > 200, (len(encoder), list(encoder)[:5])
torch.save(encoder, target)
print(f"  [ok] clip_vit_L.pth rebuilt: {len(encoder)} tensors from '{prefix}visual_encoder.*' "
      f"({len(branches)} branch(es) in the checkpoint)")
PY
else
    ok "clip_vit_L.pth present ($(du -h "${CLIP_L}" | cut -f1))"
fi

# reduce LAVIS to the Q-Former code DEADiff needs (the full package imports datasets/video readers)
LAVIS_DIR=$("${VENV}/bin/python" -c "import importlib.util as u; print(u.find_spec('lavis').submodule_search_locations[0])")
sed -i -E '/^from lavis\.(datasets\.builders|models|processors|tasks) import \*/d' "${LAVIS_DIR}/__init__.py"
[[ -f "${LAVIS_DIR}/models/__init__.py.orig" ]] || cp "${LAVIS_DIR}/models/__init__.py" "${LAVIS_DIR}/models/__init__.py.orig"
printf '%s\n' '"""Reduced for DEADiff: submodules are imported directly; the registry needs BaseModel."""' \
    'from lavis.models.base_model import BaseModel  # noqa: F401' > "${LAVIS_DIR}/models/__init__.py"
ok "LAVIS reduced in ${LAVIS_DIR}"

# openai-CLIP: `from pkg_resources import packaging` breaks with new setuptools → import packaging directly (same object)
CLIP_PY=$("${VENV}/bin/python" -c "import importlib.util as u; s=u.find_spec('clip'); print(s.submodule_search_locations[0] + '/clip.py' if s else '')")
[[ -f "${CLIP_PY}" ]] && sed -i 's/^from pkg_resources import packaging$/import packaging.version/' "${CLIP_PY}" && ok "clip.py pkg_resources import updated"

# DEADiff: pytorch-lightning 1.x import → 2.x location (same function)
sed -i 's/from pytorch_lightning.utilities.distributed import rank_zero_only/from pytorch_lightning.utilities.rank_zero import rank_zero_only/' \
    "${REPO}/ldm/models/diffusion/ddpm.py" && ok "ddpm.py import updated"

echo "== import test"
cd "${REPO}" && "${VENV}/bin/python" - <<'PY' || fail "DEADiff import failed (paste the traceback)"
import sys; sys.path.insert(0, ".")
from lavis.models.blip2_models.blip2_qformer import Blip2Qformer  # noqa: F401
from ldm.controlnet.cldm.cldm import ControlDualBlipDiffusion      # noqa: F401
print("  [ok] DEADiff modules import")
PY

echo "== one test image (style 0 × content 0)"
TEST_OUT=/scratch/project_2009907/sketch_flow/results/benchmark_50x50/outputs/deadiff
"${VENV}/bin/python" /projappl/project_2009907/sketch_flow/05_inference/run_benchmark_baselines.py --method deadiff --styles 0 \
    --limit-contents 2 || fail "test painting failed (paste the traceback)"
ls -l "${TEST_OUT}" | head
echo "DEADiff ready. Benchmark (one array task per style):"
cat <<'EOF'
  C=/projappl/project_2009907/sketch_flow; F=/scratch/project_2009907/sketch_flow/results/final_runs
  sbatch --job-name=bench_deadiff --time=01:00:00 --array=0-49%10 --cpus-per-task=8 \
    --export=HOME,CSC_ENV_INIT_NON_INTERACTIVE=yes,TRACK_GROUP=benchmark,TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    --output=$F/logs/%x_%A_%a.out --error=$F/logs/%x_%A_%a.err $C/07_experiments/final_runs/job_tracked.sh \
    /scratch/project_2009907/sketch_flow/baselines/venv_deadiff/bin/python $C/05_inference/run_benchmark_baselines.py --method deadiff --styles array
EOF