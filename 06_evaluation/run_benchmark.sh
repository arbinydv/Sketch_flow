#!/bin/bash --login
#SBATCH --job-name=bench50
#SBATCH --account=project_2009907
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --time=10:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --output=/scratch/project_2009907/sketch_flow/training/logs/%x_%j.out
#SBATCH --error=/scratch/project_2009907/sketch_flow/training/logs/%x_%j.err
#SBATCH --export=HOME,CSC_ENV_INIT_NON_INTERACTIVE=yes

# 50 x 50 benchmark: plan, SketchFlow outputs, fast baselines and the report (steps: ours, baselines, report).
#
# Usage:
#   bash /projappl/project_2009907/sketch_flow/07_experiments/baselines/setup_baselines.sh
#   sbatch /projappl/project_2009907/sketch_flow/06_evaluation/run_benchmark.sh                 # ours baselines report
#   sbatch .../run_benchmark.sh ours          # plan + SketchFlow images + interim report (ours only)
#   sbatch .../run_benchmark.sh baselines     # TxST, AdaIN, WCT, ArtFlow-AdaIN, ArtFlow-WCT
#   sbatch .../run_benchmark.sh report        # notebook again: report with every complete method

export SLURM_EXPORT_ENV=ALL
CODE=/projappl/project_2009907/sketch_flow
NOTEBOOK="${CODE}/06_evaluation/02_benchmark.ipynb"
RUNNER="${CODE}/05_inference/run_baselines.py"
EXECUTED_DIR="${BENCH_REPORT_DIR:-/scratch/project_2009907/sketch_flow/results/benchmark_50x50/report}/executed"
PYTORCH_MODULE="${PYTORCH_MODULE:-python-pytorch}"
STEPS=("$@")
[[ ${#STEPS[@]} -eq 0 ]] && STEPS=(ours baselines report)
want() { [[ " ${STEPS[*]} " == *" $1 "* ]]; }

module purge
module load "${PYTORCH_MODULE}" || { echo "ERROR: could not load ${PYTORCH_MODULE}"; exit 1; }
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export HF_HOME=/scratch/project_2009907/sketch_flow/hf_cache
export TORCH_HOME=/scratch/project_2009907/sketch_flow/hf_cache/torch
mkdir -p "${EXECUTED_DIR}"
python -c "import nbconvert, nbclient, ipykernel" 2>/dev/null || python -m pip install --user --quiet nbconvert nbclient ipykernel
# TxST's dependencies for this (GPU, arm64) module, as in run_prompt_following_txst.sh
if ! python -c "import ftfy, regex, einops, pytorch_lightning" 2>/dev/null; then
    python -m pip install --user --quiet ftfy regex einops
    python -m pip install --user --quiet --no-deps pytorch-lightning lightning-utilities torchmetrics
fi

run_notebook() {   # $1 = name of the executed copy
    python -m nbconvert --to notebook --execute "${NOTEBOOK}" --output "$1" --output-dir "${EXECUTED_DIR}" \
        --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3
}

echo "Job ${SLURM_JOB_ID} on $(hostname) - steps: ${STEPS[*]} - $(date)"
STATUS=0
if want ours; then
    echo "── plan + SketchFlow + interim report"
    run_notebook "10_ours_${SLURM_JOB_ID}.ipynb" || exit 1
fi
if want baselines; then
    for METHOD in txst adain wct artflow_adain artflow_wct; do
        echo "── ${METHOD}  ($(date +%T))"
        python "${RUNNER}" --method "${METHOD}" || { echo "!! ${METHOD} failed – continuing"; STATUS=1; }
    done
fi
if want report; then
    echo "── report"
    run_notebook "10_report_${SLURM_JOB_ID}.ipynb" || STATUS=1
fi
echo "Report: ${BENCH_REPORT_DIR:-/scratch/project_2009907/sketch_flow/results/benchmark_50x50/report}/report.md"
echo "End: $(date), exit status ${STATUS}"
exit ${STATUS}
