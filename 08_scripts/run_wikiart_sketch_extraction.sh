#!/bin/bash --login
#SBATCH --job-name=nb_gpu
#SBATCH --account=project_2009907
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=/scratch/project_2009907/sketch_flow/preprocessing/logs/%x_%j.out
#SBATCH --error=/scratch/project_2009907/sketch_flow/preprocessing/logs/%x_%j.err
#SBATCH --export=HOME,CSC_ENV_INIT_NON_INTERACTIVE=yes

# Run a notebook unattended on one GH200 (the notebook stays the single source of code).
#
# Before the first submit (Slurm cannot create the log folder itself):
#   mkdir -p /scratch/project_2009907/sketch_flow/preprocessing/logs
# Submit from the GPU login node (roihu-gpu.csc.fi), e.g. AniLines:
#   sbatch --job-name=anilines /projappl/project_2009907/sketch_flow/08_scripts/run_notebook_gpu.sh \
#       /projappl/project_2009907/sketch_flow/01_sketch_extraction/aniLines_sketch/03_anilines_full_extraction.ipynb
# Follow progress:
#   tail -f /scratch/project_2009907/sketch_flow/preprocessing/logs/anilines_<jobid>.out
#
# Output: the notebook's own files (sketches, CSVs, figures) + an executed copy of the
# notebook with all printed output and plots in the log folder.

export SLURM_EXPORT_ENV=ALL

NOTEBOOK="${1:?Usage: sbatch run_wikiart_sketch_extraction.sh /path/to/notebook.ipynb}"
# Same module as the Jupyter session of the AniLines pilot. Check with: module spider pytorch
PYTORCH_MODULE="${PYTORCH_MODULE:-python-pytorch}"
LOG_DIR=/scratch/project_2009907/sketch_flow/preprocessing/logs
NAME="$(basename "${NOTEBOOK}" .ipynb)_${SLURM_JOB_ID:-local}"

module purge
if ! module load "${PYTORCH_MODULE}"; then
    echo "ERROR: could not load module '${PYTORCH_MODULE}'. Find the right name with"
    echo "       'module spider pytorch' on roihu-gpu and resubmit with"
    echo "       sbatch --export=HOME,CSC_ENV_INIT_NON_INTERACTIVE=yes,PYTORCH_MODULE=<name> ..."
    exit 1
fi

# Fail fast with a clear message if a package the notebooks need is missing
if ! python -c "import torch, cv2, pandas, PIL, matplotlib" 2>/tmp/import_error_$$; then
    echo "ERROR: missing Python package in module '${PYTORCH_MODULE}':"
    tail -1 /tmp/import_error_$$
    echo "       For cv2, install once on the login node with the module loaded:"
    echo "       module load ${PYTORCH_MODULE} && pip install --user opencv-python-headless"
    exit 1
fi
python -c "import torch; print(f'torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}')"

export TQDM_MININTERVAL=30   # one progress line every 30 s instead of a flood
export PYTHONUNBUFFERED=1

echo "Notebook: ${NOTEBOOK}"
echo "Node: $(hostname) ($(uname -m)), CPUs: ${SLURM_CPUS_PER_TASK}, $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"
echo "Start: $(date)"

if python -c "import nbconvert, ipykernel" 2>/dev/null; then
    # Preferred: execute with Jupyter and keep an executed copy (outputs + plots)
    jupyter nbconvert --to notebook --execute \
        --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 \
        --output-dir "${LOG_DIR}" --output "${NAME}" "${NOTEBOOK}"
    STATUS=$?
    echo "Executed notebook: ${LOG_DIR}/${NAME}.ipynb"
else
    # Fallback without Jupyter: run the code cells in order with plain Python
    echo "nbconvert/ipykernel not available: running the code cells with plain Python"
    export MPLBACKEND=Agg    # no display; the notebook still saves its figures as PNG
    python - "${NOTEBOOK}" <<'EOF'
import json
import sys

notebook = json.load(open(sys.argv[1]))
cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
namespace = {"__name__": "__main__"}
for number, cell in enumerate(cells, start=1):
    source = "".join(cell["source"])
    source = "\n".join(line for line in source.splitlines()
                       if not line.lstrip().startswith(("!", "%")))   # skip shell/magics
    print(f"\n===== cell {number}/{len(cells)} =====", flush=True)
    exec(compile(source, f"<cell {number}>", "exec"), namespace)
EOF
    STATUS=$?
fi

echo "End: $(date), exit status ${STATUS}"
exit ${STATUS}