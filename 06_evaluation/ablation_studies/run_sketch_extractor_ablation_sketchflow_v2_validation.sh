#!/bin/bash --login
#SBATCH --job-name=sketch_extractor_ablation_sketchflow_v2_validation
#SBATCH --account=project_2009907
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=/scratch/project_2009907/sketch_flow/training/logs/%x_%j.out
#SBATCH --error=/scratch/project_2009907/sketch_flow/training/logs/%x_%j.err
#SBATCH --export=HOME,CSC_ENV_INIT_NON_INTERACTIVE=yes

# Sketch-extractor ablation of SketchFlow v2 (validation): AniLines vs Canny vs HED, no retraining
# Runs ablation_studies/sketch_extractor_ablation_sketchflow_v2_validation.ipynb headless (≈ 1–1.5 h).
#
#   sbatch /projappl/project_2009907/sketch_flow/06_evaluation/ablation_studies/run_sketch_extractor_ablation_sketchflow_v2_validation.sh
#
# Results : /scratch/project_2009907/sketch_flow/results/five_metric_evaluation/validation_ablation/sketch_extractor/
# Follow  : tail -f /scratch/project_2009907/sketch_flow/training/logs/sketch_extractor_ablation_sketchflow_v2_validation_<jobid>.out

export SLURM_EXPORT_ENV=ALL
NOTEBOOK=/projappl/project_2009907/sketch_flow/06_evaluation/ablation_studies/sketch_extractor_ablation_sketchflow_v2_validation.ipynb
RESULTS=/scratch/project_2009907/sketch_flow/results/five_metric_evaluation/validation_ablation/sketch_extractor
EXECUTED_DIR=${RESULTS}/executed
[[ -f "${NOTEBOOK}" ]] || { echo "ERROR: notebook not found: ${NOTEBOOK}"; exit 1; }

module purge
module load python-pytorch || { echo "ERROR: could not load python-pytorch"; exit 1; }
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
export HF_HOME=/scratch/project_2009907/sketch_flow/hf_cache
export TORCH_HOME=/scratch/project_2009907/sketch_flow/hf_cache/torch
mkdir -p "${EXECUTED_DIR}" /scratch/project_2009907/sketch_flow/training/logs

python -c "import torch; assert torch.cuda.is_available(), 'no GPU PyTorch on this node'; print('GPU:', torch.cuda.get_device_name())" \
    || exit 1
# the AniLines reference must exist (written by the loss ablation): plan, v2 outputs and their cached scores
VAL=/scratch/project_2009907/sketch_flow/results/five_metric_evaluation/validation_ablation
[[ -f "${VAL}/plan/contents.csv" ]] || { echo "ERROR: ${VAL}/plan/contents.csv missing (run the loss ablation first)"; exit 1; }
N=$(ls "${VAL}/outputs/v2" 2>/dev/null | wc -l)
echo "AniLines reference outputs (v2): ${N}"
[[ "${N}" -ge 2500 ]] || { echo "ERROR: ${VAL}/outputs/v2 has ${N} of 2500 outputs"; exit 1; }
# Canny needs OpenCV, HED downloads lllyasviel/Annotators/ControlNetHED.pth once into HF_HOME
python -c "import cv2" 2>/dev/null || python -m pip install --user --quiet opencv-python-headless \
    || { echo "ERROR: could not install OpenCV"; exit 1; }
python -c "import cv2, huggingface_hub; print('cv2', cv2.__version__)" || exit 1
if ! python -c "import nbconvert, nbclient, ipykernel" 2>/dev/null; then
    python -m pip install --user --quiet nbconvert nbclient ipykernel || { echo "ERROR: nbconvert install failed"; exit 1; }
fi

echo "Job ${SLURM_JOB_ID} on $(hostname) · start $(date)"
OUTPUT_NAME="sketch_extractor_ablation_sketchflow_v2_validation_${SLURM_JOB_ID}.ipynb"
python -m nbconvert --to notebook --execute "${NOTEBOOK}" --output "${OUTPUT_NAME}" --output-dir "${EXECUTED_DIR}" \
    --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3
STATUS=$?

echo "Executed notebook: ${EXECUTED_DIR}/${OUTPUT_NAME}"
for TABLE in "${RESULTS}/table_sketch_extractor_validation.md" "${RESULTS}/table_paired_decisions_sketch_extractor_validation.md"; do
    [[ -f "${TABLE}" ]] && { echo; cat "${TABLE}"; }
done
echo "End: $(date), exit status ${STATUS}"
exit ${STATUS}
