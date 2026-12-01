#!/bin/bash
# =============================================================================
# SketchFlow · Stage 2 on the new Stage-1 base (run on a Roihu LOGIN node).
#
# Stage 1 v2 result (validation reconstruction, rule fixed in advance: lowest FID, LPIPS breaks ties):
#   s1_cos50k_flip / ema_0050000   FID 65.11  LPIPS 0.309  SSIM 0.602   <- winner (end of its own schedule)
#   main_b2_noise  / ema_0025000   FID 66.30  LPIPS 0.312  SSIM 0.608   (E2, early-stopped)
# This script repeats exactly the T1 recipe on the winner and compares it with T1 on the validation split.
#
#   tr_T1F      T1 recipe (10k steps, lr 2e-5, dir/supcon/con = 1/1/1) from s1_cos50k_flip/ema_0050000  ≈ 3.6 h
#   sw_T1F      step sweep 2k…10k at omega 1 (validation, Protocol A, 6 sketches)  -> Stage-2 length
#   cmp_g1      E2, S1F, T1, T1F at omega 1,    25 steps (validation)  -> stage contributions
#   cmp_g125    E2, S1F, T1, T1F at omega 1.25,  5 steps (validation)  -> selected inference setting
#   suite_T1F   evaluation suite (reconstruction, validation) for T1F and T1
#
# Decision rule (fixed now): T1F replaces T1 as the final model unless, at omega 1.25 / 5 steps on validation,
# it is worse than T1 in BOTH style-swap recognition and content similarity. The ablations keep E2 (25k) and
# its Stage-2 variants as the reference, as decided.
#
#   bash /projappl/project_2009907/sketch_flow/07_experiments/final_runs/submit_t1f.sh
# =============================================================================
set -uo pipefail
C=/projappl/project_2009907/sketch_flow
J="${C}/07_experiments/final_runs/job_tracked.sh"
EXP=/scratch/project_2009907/sketch_flow/experiments
E="HOME,CSC_ENV_INIT_NON_INTERACTIVE=yes,TRACK_GROUP=t1f"
TRAIN="bash -l ${C}/04_training/run_finetune_t1.sh"
COMPARE="bash -l ${C}/06_evaluation/run_compare_e2_t1.sh"
EVAL="bash -l ${C}/06_evaluation/run_eval.sh"

BASE_RUN=s1_cos50k_flip
BASE_CKPT=ema_0050000.pt
RUN=e2ft_T1F_10k

if [[ ! -f "${EXP}/${BASE_RUN}/checkpoints/${BASE_CKPT}" ]]; then
    echo "ERROR: ${EXP}/${BASE_RUN}/checkpoints/${BASE_CKPT} not found"; exit 1
fi

E2="E2:main_b2_noise:ema_0025000.pt"
S1F="S1F:${BASE_RUN}:${BASE_CKPT}"
T1="T1:e2ft_T1_10k:ema_final.pt"
T1F="T1F:${RUN}:ema_final.pt"

# 1. Stage 2 (same recipe as T1; the script saves and stops before the time limit, resubmit to continue)
T=$(sbatch --parsable --job-name="tr_T1F" --time=12:00:00 --export="${E},TRACK_LABEL=tr_T1F" "${J}" \
    ${TRAIN} --run-name "${RUN}" --base-run "${BASE_RUN}" --base-checkpoint "${BASE_CKPT}" \
             --steps 10000 --keep-ema-every 2000)
echo "  Stage 2 on ${BASE_RUN}/${BASE_CKPT}: ${T}"

# 2. step sweep of the new run (validation, omega 1)
MODELS="${S1F}"
for K in 2 4 6 8; do MODELS+=",T1F@${K}k:${RUN}:ema_000${K}000.pt"; done
MODELS+=",T1F@10k:${RUN}:ema_final.pt"
sbatch --dependency="afterok:${T}" --job-name=sw_T1F --time=05:00:00 \
    --export="${E},TRACK_LABEL=sw_T1F" "${J}" ${COMPARE} "${MODELS}" 1.0 val 6 > /dev/null

# 3. old vs new base, both stages (validation)
sbatch --dependency="afterok:${T}" --job-name=cmp_g1 --time=04:00:00 \
    --export="${E},TRACK_LABEL=cmp_g1" "${J}" ${COMPARE} "${E2},${S1F},${T1},${T1F}" 1.0 val 6 > /dev/null
sbatch --dependency="afterok:${T}" --job-name=cmp_g125 --time=04:00:00 \
    --export="${E},TRACK_LABEL=cmp_g125" "${J}" env COMPARE_NFE=5 \
    ${COMPARE} "${E2},${S1F},${T1},${T1F}" 1.25 val 6 > /dev/null

# 4. evaluation suite, reconstruction on validation (T1F and T1 on the same split)
sbatch --dependency="afterok:${T}" --job-name=suite_T1F --time=03:00:00 \
    --export="${E},TRACK_LABEL=suite_T1F" "${J}" bash -lc \
    "${EVAL} --run ${RUN} --checkpoint ema_final.pt --label T1F_val --settings recon --recon-split val; \
     ${EVAL} --run e2ft_T1_10k --checkpoint ema_final.pt --label T1_val --settings recon --recon-split val" \
    > /dev/null
echo "  sweep, comparisons and suite queued after ${T}"
squeue --me

cat <<'EOF'

When everything has finished, print the results with:
  R=/scratch/project_2009907/sketch_flow/results
  for d in $(ls -dt ${R}/prompt_following/*T1F*_val | head -3); do echo "== $d"; cat $d/summary.csv; done
  python3 -c "import json;[print(n, json.load(open(f'${R}/eval_suite/{n}/summary.json'))['recon']) for n in ('T1F_val','T1_val')]"
  grep -h "step\|Error" ${R}/final_runs/logs/tr_T1F_*.out | tail -5
EOF
