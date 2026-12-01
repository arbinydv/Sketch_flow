#!/bin/bash --login
#SBATCH --job-name=sketchflow_eval
#SBATCH --account=project_2009907
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --time=01:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=/scratch/project_2009907/sketch_flow/training/logs/%x_%j.out
#SBATCH --error=/scratch/project_2009907/sketch_flow/training/logs/%x_%j.err
#SBATCH --export=HOME,CSC_ENV_INIT_NON_INTERACTIVE=yes

# SketchFlow evaluation suite on one GH200. All arguments are passed to evaluate_suite.py.
# Same environment handling as 04_training/run_stage1.sh (clean login shell -> arm64 GPU module tree).
#
# 0) Once: install the metric packages for the GPU (aarch64) user site and download their weights, then check.
#    --no-deps keeps the module's own torch/numpy/huggingface packages untouched.
#   sbatch --partition=gputest --time=00:15:00 --job-name=ev_setup \
#       /projappl/project_2009907/sketch_flow/06_evaluation/run_eval.sh install
#
# 1) Smoke test (16 images per setting):
#   sbatch --partition=gputest --time=00:15:00 --job-name=ev_smoke \
#       /projappl/project_2009907/sketch_flow/06_evaluation/run_eval.sh --run main_b2_noise --label smoke --limit 16
#
# 2) One job per model (they run in parallel):
#   S=/projappl/project_2009907/sketch_flow/06_evaluation/run_eval.sh
#   sbatch --job-name=ev_E2 $S --run main_b2_noise --label E2
#   for R in main_b2 abl_notext abl_nosketch abl_detail abl_patch4 abl_sigma05 abl_small; do
#       sbatch --job-name=ev_$R $S --run $R; done
#   sbatch --job-name=ev_D010 $S --run e2ft_D010 --checkpoint ema_best.pt --label D010
#
# 3) Table of all results (login node, no GPU needed):
#   module load python-pytorch && python /projappl/project_2009907/sketch_flow/06_evaluation/evaluate_suite.py --aggregate
#
# Follow:  tail -f /scratch/project_2009907/sketch_flow/training/logs/<job-name>_<jobid>.out

export SLURM_EXPORT_ENV=ALL
EVAL_SCRIPT=/projappl/project_2009907/sketch_flow/06_evaluation/evaluate_suite.py
PYTORCH_MODULE="${PYTORCH_MODULE:-python-pytorch}"

module purge
if ! module load "${PYTORCH_MODULE}"; then
    echo "ERROR: could not load module '${PYTORCH_MODULE}'"; exit 1
fi
export PYTHONUNBUFFERED=1
export HF_HOME=/scratch/project_2009907/sketch_flow/hf_cache
export TORCH_HOME=/scratch/project_2009907/sketch_flow/hf_cache/torch

echo "Job ${SLURM_JOB_ID} on $(hostname) ($(uname -m)), $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"
echo "Args: $*"
echo "Start: $(date)"

if [[ "${1:-}" == "install" ]]; then
    python -m pip install --user --no-deps torchmetrics lightning-utilities torch-fidelity lpips
    python "${EVAL_SCRIPT}" --check
    STATUS=$?
else
    python "${EVAL_SCRIPT}" "$@"
    STATUS=$?
fi

echo "End: $(date), exit status ${STATUS}"
exit ${STATUS}
