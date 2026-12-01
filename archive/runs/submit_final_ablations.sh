#!/bin/bash
# Research-plan ablations rerun on the final recipe (reference: S1F for Stage 1, T1F for Stage 2), plus their evaluation.
#
#   Stage 1 (50k steps, image flipping, sigma 1 unless changed; one change per run, compared with S1F):
#     abl_f_notext    no text prompt                    (conditioning)
#     abl_f_nosketch  no sketch channels, z_t only      (content input)
#     abl_f_detail    detail sketch only                (content input)
#     abl_f_sigma0    source noise 0                    (content input)
#     abl_f_sigma05   source noise 0.5                  (content input)
#   Stage 2 from S1F (10k steps, T1F recipe, one loss removed, compared with T1F):
#     t1f_dircon_10k, t1f_supconcon_10k, t1f_dirsupcon_10k
#   Inference on T1F (validation): guidance 3 and 5 at 5 steps; 1, 10, 25 and 50 steps at guidance 1.25
#   Evaluation (test): evaluation suite for every new model and S1F; prompt following at guidance 1.25, 5 steps
#
# Usage (Roihu login node):
#   bash /projappl/project_2009907/sketch_flow/07_experiments/final_runs/submit_final_ablations.sh
#   DRY_RUN=1 bash .../submit_final_ablations.sh      # print the jobs, submit nothing
set -uo pipefail
C=/projappl/project_2009907/sketch_flow
J="${C}/07_experiments/final_runs/job_tracked.sh"
EXP=/scratch/project_2009907/sketch_flow/experiments
E="HOME,CSC_ENV_INIT_NON_INTERACTIVE=yes,TRACK_GROUP=ablation"
TRAIN1="bash -l ${C}/04_training/run_train.sh"
TRAIN2="bash -l ${C}/04_training/run_finetune_t1.sh"
EVAL="bash -l ${C}/06_evaluation/run_eval.sh"
COMPARE="bash -l ${C}/06_evaluation/run_compare_e2_t1.sh"
BASE_RUN=s1_cos50k_flip; BASE_CKPT=ema_0050000.pt

sub() {   # sub NAME TIME DEPENDENCY EXTRA_EXPORT -- COMMAND ...   -> job id
    local name=$1 time=$2 dep=$3 extra=$4; shift 5
    local opts=(--parsable --job-name="${name}" --time="${time}" --export="${E},TRACK_LABEL=${name}${extra:+,${extra}}")
    [[ -n "${dep}" ]] && opts+=(--dependency="${dep}")
    if [[ "${DRY_RUN:-0}" == "1" ]]; then echo "sbatch ${opts[*]} ${J} $*" >&2; echo "DRY"; return; fi
    sbatch "${opts[@]}" "${J}" "$@"
}

[[ -f "${EXP}/${BASE_RUN}/checkpoints/${BASE_CKPT}" ]] || { echo "Missing ${BASE_RUN}/${BASE_CKPT}"; exit 1; }
[[ -f "${EXP}/e2ft_T1F_10k/checkpoints/ema_final.pt" ]] || { echo "Missing e2ft_T1F_10k/ema_final.pt"; exit 1; }

# ---- Stage 1 ablations
declare -A S1=( [abl_f_notext]="--no-text" [abl_f_nosketch]="--sketch-cond none" [abl_f_detail]="--sketch-cond detail"
                [abl_f_sigma0]="--source-noise 0.0" [abl_f_sigma05]="--source-noise 0.5" )
S1_DEPS=""; S1_MODELS="S1F:${BASE_RUN}:${BASE_CKPT}"
for R in abl_f_notext abl_f_nosketch abl_f_detail abl_f_sigma0 abl_f_sigma05; do
    NOISE="--source-noise 1.0"; [[ ${S1[$R]} == --source-noise* ]] && NOISE=""
    # shellcheck disable=SC2086
    T=$(sub "tr_${R}" 04:00:00 "" "" -- ${TRAIN1} --run-name "${R}" --steps 50000 --hflip --keep-ema-every 10000 ${NOISE} ${S1[$R]})
    sub "ev_${R}" 01:00:00 "afterok:${T}" "" -- ${EVAL} --run "${R}" --checkpoint ema_0050000.pt --label "${R}" > /dev/null
    S1_DEPS+=":${T}"; S1_MODELS+=",${R}:${R}:ema_0050000.pt"
    echo "  ${R}: ${T}"
done
sub ev_S1F 01:00:00 "" "" -- ${EVAL} --run "${BASE_RUN}" --checkpoint "${BASE_CKPT}" --label S1F > /dev/null
sub pf_stage1_abl 04:00:00 "afterok${S1_DEPS}" "COMPARE_NFE=5" -- ${COMPARE} "${S1_MODELS}" 1.25 test 10 > /dev/null

# ---- Stage 2 loss ablations from S1F
declare -A S2=( [t1f_dircon_10k]="dir,con" [t1f_supconcon_10k]="supcon,con" [t1f_dirsupcon_10k]="dir,supcon" )
S2_DEPS=""; S2_MODELS="T1F:e2ft_T1F_10k:ema_final.pt"
for R in t1f_dircon_10k t1f_supconcon_10k t1f_dirsupcon_10k; do
    T=$(sub "tr_${R}" 12:00:00 "" "" -- ${TRAIN2} --run-name "${R}" --base-run "${BASE_RUN}" --base-checkpoint "${BASE_CKPT}" \
        --steps 10000 --losses "${S2[$R]}")
    sub "ev_${R}" 01:00:00 "afterok:${T}" "" -- ${EVAL} --run "${R}" --checkpoint ema_final.pt --label "${R}" > /dev/null
    S2_DEPS+=":${T}"; S2_MODELS+=",${R}:${R}:ema_final.pt"
    echo "  ${R}: ${T}"
done
sub pf_stage2_abl 04:00:00 "afterok${S2_DEPS}" "COMPARE_NFE=5" -- ${COMPARE} "${S2_MODELS}" 1.25 test 10 > /dev/null

# ---- inference ablation on T1F (validation)
T1F="T1F:e2ft_T1F_10k:ema_final.pt"
for G in 3.0 5.0; do sub "inf_g${G}" 03:00:00 "" "COMPARE_NFE=5" -- ${COMPARE} "${T1F}" "${G}" val 6 > /dev/null; done
for N in 1 10 25 50; do sub "inf_n${N}" 03:00:00 "" "COMPARE_NFE=${N}" -- ${COMPARE} "${T1F}" 1.25 val 6 > /dev/null; done

echo "  evaluations queued after their trainings"
[[ "${DRY_RUN:-0}" == "1" ]] || squeue --me
