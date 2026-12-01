#!/bin/bash --login
#SBATCH --job-name=sketchflow_t1
#SBATCH --account=project_2009907
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=/scratch/project_2009907/sketch_flow/training/logs/%x_%j.out
#SBATCH --error=/scratch/project_2009907/sketch_flow/training/logs/%x_%j.err
#SBATCH --export=HOME,CSC_ENV_INIT_NON_INTERACTIVE=yes

# T1 fine-tune of E2 (finetune_txst_simple.py) on one GH200. All arguments go to the Python script.
# Same environment handling as run_finetune.sh (clean login shell -> arm64 GPU module tree).
#
# 1) Smoke test (20 steps: plumbing, timing, memory):
#   sbatch --partition=gputest --time=00:15:00 --job-name=t1_smoke \
#       /projappl/project_2009907/sketch_flow/04_training/run_finetune_t1.sh --run-name t1_smoke --smoke
#
# 2) Main run + loss ablation (CLAST Table 3 style), 3k steps each, in parallel:
#   S=/projappl/project_2009907/sketch_flow/04_training/run_finetune_t1.sh
#   sbatch --job-name=t1_full    $S --run-name e2ft_T1_dir_supcon_con --losses dir,supcon,con
#   sbatch --job-name=t1_dircon  $S --run-name e2ft_T1_dir_con        --losses dir,con
#   sbatch --job-name=t1_supcon  $S --run-name e2ft_T1_supcon_con     --losses supcon,con
#
# 3) Evaluate a finished run with the CLIP-alignment notebook (final EMA, no CLIP-based selection):
#   sbatch /projappl/project_2009907/sketch_flow/06_evaluation/run_clip_alignment.sh \
#       T1 e2ft_T1_dir_supcon_con ema_final.pt 1.0
#
# If a job hits the time limit it saves and stops; resubmit the same command to continue.
# Follow:  tail -f /scratch/project_2009907/sketch_flow/training/logs/<job-name>_<jobid>.out

export SLURM_EXPORT_ENV=ALL
TRAIN_SCRIPT=/projappl/project_2009907/sketch_flow/04_training/finetune_txst_simple.py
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
