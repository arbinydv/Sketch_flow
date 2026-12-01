#!/bin/bash --login
#SBATCH --job-name=final_test_comparison_sketchflow_v2_all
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

# Final test comparison: SketchFlow v2 vs all baselines (run once)
# Runs final_test/final_test_comparison_sketchflow_v2_all_baselines.ipynb headless (≈ 60–80 min).
#
#   sbatch /projappl/project_2009907/sketch_flow/06_evaluation/final_test/run_final_test_comparison_sketchflow_v2_all_baselines.sh
#
# Results : /scratch/project_2009907/sketch_flow/results/five_metric_evaluation/test_final/
# Follow  : tail -f /scratch/project_2009907/sketch_flow/training/logs/final_test_comparison_sketchflow_v2_all_<jobid>.out

export SLURM_EXPORT_ENV=ALL
NOTEBOOK=/projappl/project_2009907/sketch_flow/06_evaluation/final_test/final_test_comparison_sketchflow_v2_all_baselines.ipynb
RESULTS=/scratch/project_2009907/sketch_flow/results/five_metric_evaluation/test_final
EXECUTED_DIR=${RESULTS}/executed
[[ -f "${NOTEBOOK}" ]] || { echo "ERROR: notebook not found: ${NOTEBOOK}"; exit 1; }
[[ -f "${HOME}/.cache/clip/ViT-B-32.pt" ]] || echo "NOTE: ~/.cache/clip/ViT-B-32.pt missing; TxST's CLIP will try to download it"
BENCH_OUT=/scratch/project_2009907/sketch_flow/results/benchmark_50x50/outputs
for KEY in sketchflow_v2_step03k_omega1_25steps_benchmark_seeds txst clipstyler adain wct artflow_adain artflow_wct deadiff; do
    N=$(ls "${BENCH_OUT}/${KEY}" 2>/dev/null | wc -l)
    echo "test outputs ${KEY}: ${N}"
    [[ "${N}" -ge 2500 ]] || { echo "ERROR: ${KEY} has ${N} of 2500 test outputs"; exit 1; }
done

module purge
module load python-pytorch || { echo "ERROR: could not load python-pytorch"; exit 1; }
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
export HF_HOME=/scratch/project_2009907/sketch_flow/hf_cache
export TORCH_HOME=/scratch/project_2009907/sketch_flow/hf_cache/torch
mkdir -p "${EXECUTED_DIR}" /scratch/project_2009907/sketch_flow/training/logs

python -c "import torch; assert torch.cuda.is_available(), 'no GPU PyTorch on this node'; print('GPU:', torch.cuda.get_device_name())" \
    || exit 1
if ! python -c "import nbconvert, nbclient, ipykernel" 2>/dev/null; then
    python -m pip install --user --quiet nbconvert nbclient ipykernel || { echo "ERROR: nbconvert install failed"; exit 1; }
fi

echo "Job ${SLURM_JOB_ID} on $(hostname) · start $(date)"
OUTPUT_NAME="final_test_comparison_sketchflow_v2_all_baselines_${SLURM_JOB_ID}.ipynb"
python -m nbconvert --to notebook --execute "${NOTEBOOK}" --output "${OUTPUT_NAME}" --output-dir "${EXECUTED_DIR}" \
    --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3
STATUS=$?

echo "Executed notebook: ${EXECUTED_DIR}/${OUTPUT_NAME}"
for TABLE in "${RESULTS}/table_five_metrics_test_all_baselines.md" "${RESULTS}/table_paired_decisions_test_all_baselines.md"; do
    [[ -f "${TABLE}" ]] && { echo; cat "${TABLE}"; }
done
echo "End: $(date), exit status ${STATUS}"
exit ${STATUS}
