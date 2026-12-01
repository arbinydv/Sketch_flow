#!/bin/bash --login
#SBATCH --job-name=sketchflow_joint
#SBATCH --account=project_2009907
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=/scratch/project_2009907/sketch_flow/training/logs/%x_%j.out
#SBATCH --error=/scratch/project_2009907/sketch_flow/training/logs/%x_%j.err
#SBATCH --export=HOME,CSC_ENV_INIT_NON_INTERACTIVE=yes

# SketchFlow joint training (train_sketchflow_joint.py) on one GH200. All arguments go to the Python script.
# Run sets: 07_experiments/final_runs/submit_joint_training.sh
#
#   sbatch /projappl/project_2009907/sketch_flow/04_training/run_train_joint.sh --run-name <name> [options]
#
# If a job hits the time limit it saves and stops; resubmit the same command to continue from checkpoints/last.pt.
# Follow:  tail -f /scratch/project_2009907/sketch_flow/training/logs/<job-name>_<jobid>.out

export SLURM_EXPORT_ENV=ALL
TRAIN_SCRIPT=/projappl/project_2009907/sketch_flow/04_training/train_sketchflow_joint.py
PYTORCH_MODULE="${PYTORCH_MODULE:-python-pytorch}"

module purge
if ! module load "${PYTORCH_MODULE}"; then
    echo "ERROR: could not load module '${PYTORCH_MODULE}'"; exit 1
fi
export PYTHONUNBUFFERED=1
export HF_HOME=/scratch/project_2009907/sketch_flow/hf_cache
export TORCH_HOME=/scratch/project_2009907/sketch_flow/hf_cache/torch
mkdir -p /scratch/project_2009907/sketch_flow/training/logs

TIME_LEFT=$(squeue -h -j "${SLURM_JOB_ID}" -o %L 2>/dev/null)
echo "Job ${SLURM_JOB_ID} on $(hostname) ($(uname -m)), $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"
echo "Time left: ${TIME_LEFT:-unknown}; args: $*"
echo "Start: $(date)"

python "${TRAIN_SCRIPT}" --time-left "${TIME_LEFT}" "$@"
STATUS=$?

echo "End: $(date), exit status ${STATUS}"
exit ${STATUS}
