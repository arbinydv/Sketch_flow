#!/bin/bash --login
#SBATCH --job-name=sketchflow_train
#SBATCH --account=project_2009907
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/scratch/project_2009907/sketch_flow/training/logs/%x_%j.out
#SBATCH --error=/scratch/project_2009907/sketch_flow/training/logs/%x_%j.err
#SBATCH --export=HOME,CSC_ENV_INIT_NON_INTERACTIVE=yes

# SketchFlow training on one GH200. All arguments are passed to train_sketchflow.py.
#
# Before the first submit:
#   mkdir -p /scratch/project_2009907/sketch_flow/training/logs
#
# 1) Smoke test (≈ 5 min, gputest starts quickly): timing, memory, checkpoint, sample grid
#   sbatch --partition=gputest --time=00:15:00 --job-name=smoke \
#       /projappl/project_2009907/sketch_flow/04_training/run_train.sh --run-name smoke --smoke
#
# 2) Main run (plan settings). If it hits the time limit it saves and stops cleanly;
#    resubmit the same command to continue from checkpoints/last.pt.
#   sbatch --job-name=main_b2 /projappl/project_2009907/sketch_flow/04_training/run_train.sh --run-name main_b2
#
# Follow:  tail -f /scratch/project_2009907/sketch_flow/training/logs/<job-name>_<jobid>.out

export SLURM_EXPORT_ENV=ALL
TRAIN_SCRIPT=/projappl/project_2009907/sketch_flow/04_training/train_sketchflow.py
PYTORCH_MODULE="${PYTORCH_MODULE:-python-pytorch}"

module purge
if ! module load "${PYTORCH_MODULE}"; then
    echo "ERROR: could not load module '${PYTORCH_MODULE}'"; exit 1
fi
export PYTHONUNBUFFERED=1
export HF_HOME=/scratch/project_2009907/sketch_flow/hf_cache

# Time left in this job (e.g. 11:59:58) → the script saves and stops 10 min before the limit
TIME_LEFT=$(squeue -h -j "${SLURM_JOB_ID}" -o %L 2>/dev/null)

echo "Job ${SLURM_JOB_ID} on $(hostname) ($(uname -m)), $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"
echo "Time left: ${TIME_LEFT:-unknown}; args: $*"
echo "Start: $(date)"

python "${TRAIN_SCRIPT}" --time-left "${TIME_LEFT}" "$@"
STATUS=$?

echo "End: $(date), exit status ${STATUS}"
exit ${STATUS}
