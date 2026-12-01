#!/bin/bash --login
#SBATCH --job-name=five_metric_eval_v2
#SBATCH --account=project_2009907
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=/scratch/project_2009907/sketch_flow/training/logs/%x_%j.out
#SBATCH --error=/scratch/project_2009907/sketch_flow/training/logs/%x_%j.err
#SBATCH --export=HOME,CSC_ENV_INIT_NON_INTERACTIVE=yes

# Runs 06_evaluation/five_metric_evaluation_sketchflow_v2.ipynb headless for ONE split:
#   val  : paints 50 validation paintings x 50 prompts with v2 and its four loss-ablation runs, scores the five metrics
#          (FID, LPIPS, SSIM, CLIP-Score ViT-B/32, style loss) against validation paintings   (~2-3 h first time)
#   test : FINAL evaluation, run once: scores the existing 50 x 50 test benchmark outputs of frozen v2, TxST and
#          CLIPStyler with the same five metrics against test paintings; nothing is painted   (~30-45 min)
#
#   sbatch /projappl/project_2009907/sketch_flow/06_evaluation/run_five_metric_evaluation_sketchflow_v2.sh val
#   sbatch /projappl/project_2009907/sketch_flow/06_evaluation/run_five_metric_evaluation_sketchflow_v2.sh test
#
# Results : /scratch/project_2009907/sketch_flow/results/five_metric_evaluation/{validation_ablation,test_final}/
# Follow  : tail -f /scratch/project_2009907/sketch_flow/training/logs/five_metric_eval_v2_<jobid>.out

SPLIT=${1:-}
[[ "${SPLIT}" == "val" || "${SPLIT}" == "test" ]] || { echo "usage: sbatch $0 val|test"; exit 1; }

export SLURM_EXPORT_ENV=ALL
NOTEBOOK=/projappl/project_2009907/sketch_flow/06_evaluation/five_metric_evaluation_sketchflow_v2.ipynb
EXPERIMENTS=/scratch/project_2009907/sketch_flow/experiments
if [[ "${SPLIT}" == "val" ]]; then
    RESULTS=/scratch/project_2009907/sketch_flow/results/five_metric_evaluation/validation_ablation
    RUNS="sketchflow_warm_10k abl_v2_no_dir abl_v2_no_supcon abl_v2_no_style abl_v2_no_con"
else
    RESULTS=/scratch/project_2009907/sketch_flow/results/five_metric_evaluation/test_final
    RUNS=""
    BENCH_OUT=/scratch/project_2009907/sketch_flow/results/benchmark_50x50/outputs
    for KEY in sketchflow_v2_step03k_omega1_25steps_benchmark_seeds txst clipstyler; do
        N=$(ls "${BENCH_OUT}/${KEY}" 2>/dev/null | wc -l)
        echo "test outputs ${KEY}: ${N}"
        [[ "${N}" -ge 2500 ]] || { echo "ERROR: ${KEY} has ${N} of 2500 test outputs"; exit 1; }
    done
fi
EXECUTED_DIR=${RESULTS}/executed

[[ -f "${NOTEBOOK}" ]] || { echo "ERROR: notebook not found: ${NOTEBOOK}"; exit 1; }
for RUN in ${RUNS}; do
    CK=${EXPERIMENTS}/${RUN}/checkpoints/ema_0003000.pt
    [[ -f "${CK}" ]] || { echo "ERROR: checkpoint not found: ${CK}"; exit 1; }
done
[[ -f "${HOME}/.cache/clip/ViT-B-32.pt" ]] || echo "NOTE: ~/.cache/clip/ViT-B-32.pt missing; TxST's CLIP will try to download it"

module purge
module load python-pytorch || { echo "ERROR: could not load python-pytorch"; exit 1; }
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
export HF_HOME=/scratch/project_2009907/sketch_flow/hf_cache
export TORCH_HOME=/scratch/project_2009907/sketch_flow/hf_cache/torch
export EVAL_SPLIT=${SPLIT}
mkdir -p "${EXECUTED_DIR}" /scratch/project_2009907/sketch_flow/training/logs

python -c "import torch; assert torch.cuda.is_available(), 'no GPU PyTorch on this node'; print('GPU:', torch.cuda.get_device_name())" \
    || exit 1
if ! python -c "import nbconvert, nbclient, ipykernel" 2>/dev/null; then
    python -m pip install --user --quiet nbconvert nbclient ipykernel || { echo "ERROR: nbconvert install failed"; exit 1; }
fi

echo "Job ${SLURM_JOB_ID} on $(hostname) · split ${SPLIT} · start $(date)"
OUTPUT_NAME="five_metric_evaluation_sketchflow_v2_${SPLIT}_${SLURM_JOB_ID}.ipynb"
python -m nbconvert --to notebook --execute "${NOTEBOOK}" --output "${OUTPUT_NAME}" --output-dir "${EXECUTED_DIR}" \
    --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3
STATUS=$?

echo "Executed notebook: ${EXECUTED_DIR}/${OUTPUT_NAME}"
for TABLE in "${RESULTS}"/table_five_metrics_*.md "${RESULTS}"/table_paired_decisions_*.md; do
    [[ -f "${TABLE}" ]] && { echo; cat "${TABLE}"; }
done
echo "End: $(date), exit status ${STATUS}"
exit ${STATUS}
