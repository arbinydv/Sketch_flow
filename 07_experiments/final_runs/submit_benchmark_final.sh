#!/bin/bash
# Finish the 50 x 50 benchmark for the final model (T1F): the missing methods and the final-setting row, then the report.
#
#   ours+baselines  T1F at guidance 1.25 / 5 steps (new row; the guidance-1 images are reused) and WCT (0 of 2,500 so far)
#   clipstyler      one array task per style (resumable: finished images are skipped)
#   deadiff         one array task per style, in its venv (only if setup_deadiff.sh env has finished)
#   report          after all of them, with every method that is complete
#
# Usage (Roihu login node):
#   bash /projappl/project_2009907/sketch_flow/07_experiments/final_runs/submit_benchmark_final.sh
set -uo pipefail
C=/projappl/project_2009907/sketch_flow
J="${C}/07_experiments/final_runs/job_tracked.sh"
F=/scratch/project_2009907/sketch_flow/results/final_runs
VENV=/scratch/project_2009907/sketch_flow/baselines/venv_deadiff
E="HOME,CSC_ENV_INIT_NON_INTERACTIVE=yes,TRACK_GROUP=benchmark,BENCH_T1=e2ft_T1F_10k:ema_final.pt,BENCH_T1_FAST=1.25:5"
BENCH="bash -l ${C}/06_evaluation/run_benchmark.sh"
RUNNER="${C}/05_inference/run_baselines.py"

grep -q t1_fast "${C}/06_evaluation/02_benchmark.ipynb" || { echo "Old benchmark notebook on Roihu: copy the new one first"; exit 1; }
grep -q visual_projection "${RUNNER}" || { echo "Old run_baselines.py on Roihu: copy the new one first"; exit 1; }

B1=$(sbatch --parsable --job-name=bench_final_ours --time=06:00:00 --mem=128G --export="${E},TRACK_LABEL=bench_final_ours" \
     "${J}" ${BENCH} ours baselines)
echo "  T1F final setting + WCT: ${B1}"

B2=$(sbatch --parsable --job-name=bench_clipstyler --time=02:00:00 --array=0-49%10 --cpus-per-task=8 --mem=48G \
     --export="${E},TRACK_LABEL=bench_clipstyler" --output="${F}/logs/%x_%A_%a.out" --error="${F}/logs/%x_%A_%a.err" \
     "${J}" python "${RUNNER}" --method clipstyler --styles array)
echo "  CLIPStyler array: ${B2}"
DEPS="afterany:${B1}:${B2}"

if [[ -x "${VENV}/bin/python" ]]; then
    B3=$(sbatch --parsable --job-name=bench_deadiff --time=01:00:00 --array=0-49%10 --cpus-per-task=8 \
         --export="${E},TRACK_LABEL=bench_deadiff" --output="${F}/logs/%x_%A_%a.out" --error="${F}/logs/%x_%A_%a.err" \
         "${J}" "${VENV}/bin/python" "${RUNNER}" --method deadiff --styles array)
    echo "  DEADiff array: ${B3}"
    DEPS="${DEPS}:${B3}"
else
    echo "  DEADiff skipped: no venv yet (run setup_deadiff.sh download, then sbatch setup_deadiff.sh env)"
fi

sbatch --dependency="${DEPS}" --job-name=bench_report --time=04:00:00 --mem=128G --export="${E},TRACK_LABEL=bench_report" \
    "${J}" ${BENCH} report > /dev/null
echo "  report queued after them"
squeue --me
cat <<'EOF'

When the report job has finished:
  B=/scratch/project_2009907/sketch_flow/results/benchmark_50x50
  head -40 $B/report/report.md; for m in wct clipstyler deadiff t1_fast; do echo "$m $(ls $B/outputs/$m 2>/dev/null | wc -l)"; done
If an array task failed: tail -20 /scratch/project_2009907/sketch_flow/results/final_runs/logs/bench_<method>_<job>_<task>.err
EOF
