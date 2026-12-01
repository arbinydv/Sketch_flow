#!/bin/bash --login
#SBATCH --job-name=sketchflow_joint_ddp
#SBATCH --account=project_2009907
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:4
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=240G
#SBATCH --output=/scratch/project_2009907/sketch_flow/training/logs/%x_%j.out
#SBATCH --error=/scratch/project_2009907/sketch_flow/training/logs/%x_%j.err
#SBATCH --export=HOME,CSC_ENV_INIT_NON_INTERACTIVE=yes

# SketchFlow joint training on ALL GPUs of one GH200 node (train_sketchflow_joint_ddp.py, data parallel).
# Same recipe and same total batch per step as the 1-GPU script; all arguments go to the Python script.
#
#   sbatch /projappl/project_2009907/sketch_flow/04_training/run_train_joint_ddp.sh --run-name <name> [options]
#   other GPU count: sbatch --gres=gpu:gh200:2 .../run_train_joint_ddp.sh ...   (detected automatically)
#
# Resumable: resubmit the same command to continue from checkpoints/last.pt.
# Follow:  tail -f /scratch/project_2009907/sketch_flow/training/logs/<job-name>_<jobid>.out

export SLURM_EXPORT_ENV=ALL
TRAIN_SCRIPT=/projappl/project_2009907/sketch_flow/04_training/train_sketchflow_joint_ddp.py
PYTORCH_MODULE="${PYTORCH_MODULE:-python-pytorch}"

module purge
if ! module load "${PYTORCH_MODULE}"; then
    echo "ERROR: could not load module '${PYTORCH_MODULE}'"; exit 1
fi
export PYTHONUNBUFFERED=1
export HF_HOME=/scratch/project_2009907/sketch_flow/hf_cache
export TORCH_HOME=/scratch/project_2009907/sketch_flow/hf_cache/torch
export OMP_NUM_THREADS=8
mkdir -p /scratch/project_2009907/sketch_flow/training/logs

N_GPUS=$(nvidia-smi --list-gpus 2>/dev/null | wc -l)
[[ "${N_GPUS}" -ge 1 ]] || { echo "ERROR: no GPU visible"; exit 1; }
TIME_LEFT=$(squeue -h -j "${SLURM_JOB_ID}" -o %L 2>/dev/null)
echo "Job ${SLURM_JOB_ID} on $(hostname) ($(uname -m)), ${N_GPUS} x $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "Time left: ${TIME_LEFT:-unknown}; args: $*"
echo "Start: $(date)"

torchrun --standalone --nproc_per_node="${N_GPUS}" "${TRAIN_SCRIPT}" --time-left "${TIME_LEFT}" "$@"
STATUS=$?

echo "End: $(date), exit status ${STATUS}"
exit ${STATUS}
