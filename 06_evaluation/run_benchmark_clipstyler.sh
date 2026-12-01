#!/bin/bash --login
#SBATCH --job-name=bench50_clipstyler
#SBATCH --account=project_2009907
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --array=0-49%10
#SBATCH --output=/scratch/project_2009907/sketch_flow/training/logs/%x_%A_%a.out
#SBATCH --error=/scratch/project_2009907/sketch_flow/training/logs/%x_%A_%a.err
#SBATCH --export=HOME,CSC_ENV_INIT_NON_INTERACTIVE=yes

# CLIPStyler on the 50 × 50 benchmark: one array task per style (= 50 content images, each optimised for
# 200 steps; about 20–40 s per image on a GH200, so 20–35 min per task, 15–30 GPU hours in total).
# At most 10 tasks run at once (%10). Needs the plan from run_benchmark.sh (step 'ours').
#
#   sbatch /projappl/project_2009907/sketch_flow/06_evaluation/run_benchmark_clipstyler.sh
#   sbatch --array=0-9 .../run_benchmark_clipstyler.sh          # first 10 styles only (quick look)
# Resumable: rerun the same command and only missing images are painted.
export SLURM_EXPORT_ENV=ALL
CODE=/projappl/project_2009907/sketch_flow
PLAN=/scratch/project_2009907/sketch_flow/results/benchmark_50x50/plan/styles.csv
[[ -f "${PLAN}" ]] || { echo "ERROR: ${PLAN} missing – run: sbatch ${CODE}/06_evaluation/run_benchmark.sh ours"; exit 1; }
[[ -d "${CODE}/07_experiments/baselines/repos/CLIPstyler" ]] || {
    echo "ERROR: CLIPstyler not cloned – run on a login node: bash ${CODE}/07_experiments/baselines/setup_baselines.sh clipstyler"; exit 1; }

module purge
module load "${PYTORCH_MODULE:-python-pytorch}" || exit 1
export PYTHONUNBUFFERED=1
export HF_HOME=/scratch/project_2009907/sketch_flow/hf_cache
export TORCH_HOME=/scratch/project_2009907/sketch_flow/hf_cache/torch

STYLE=${SLURM_ARRAY_TASK_ID:-0}
echo "Task ${SLURM_ARRAY_JOB_ID:-local}_${STYLE} on $(hostname) · style ${STYLE} · $(date)"
python "${CODE}/05_inference/run_benchmark_baselines.py" --method clipstyler --styles "${STYLE}"
STATUS=$?
echo "End: $(date), exit status ${STATUS}"
exit ${STATUS}
