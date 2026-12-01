#!/bin/bash --login
#SBATCH --job-name=sketchflow_stage1
#SBATCH --account=project_2009907
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Slurm job for Stage 1 (paired flow matching): train_stage1.py
# The #SBATCH lines are set for CSC Roihu (one GH200 GPU); change account, partition and GPU for another cluster.
# All arguments are passed to the Python script. Submit from the repository root:
#
#   mkdir -p logs
#   sbatch 04_training/run_stage1.sh --run-name smoke --smoke                  # short test run
#   sbatch 04_training/run_stage1.sh --run-name stage1 --steps 50000 --hflip --source-noise 1.0
#
# A run that reaches the time limit saves and stops; submitting the same command again continues from
# checkpoints/last.pt.
#
# Settings (environment variables):
#   SKETCHFLOW_PROJAPPL  repository root (default: the folder sbatch was called from)
#   SKETCHFLOW_SCRATCH   folder for data, checkpoints and results (default: see 08_scripts/sketchflow/paths.py)
#   PYTORCH_MODULE       environment module to load, if the cluster uses modules (default: python-pytorch)

REPO="${SKETCHFLOW_PROJAPPL:-${SLURM_SUBMIT_DIR:-$(pwd)}}"    # repository root
if command -v module > /dev/null 2>&1; then
    module purge
    module load "${PYTORCH_MODULE:-python-pytorch}" || { echo "ERROR: could not load the PyTorch module"; exit 1; }
fi
export PYTHONUNBUFFERED=1
[ -n "${SKETCHFLOW_SCRATCH:-}" ] && export HF_HOME="${HF_HOME:-$SKETCHFLOW_SCRATCH/hf_cache}"

TIME_LEFT=$(squeue -h -j "${SLURM_JOB_ID}" -o %L 2>/dev/null)
echo "Job ${SLURM_JOB_ID} on $(hostname), GPU $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"
echo "Time left: ${TIME_LEFT:-unknown}; args: $*"

python "${REPO}/04_training/train_stage1.py" --time-left "${TIME_LEFT}" "$@"
STATUS=$?
echo "End: $(date), exit status ${STATUS}"
exit ${STATUS}
