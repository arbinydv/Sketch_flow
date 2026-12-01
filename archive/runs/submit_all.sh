#!/bin/bash
# =============================================================================
# SketchFlow · submit every remaining training, evaluation and ablation job (run on a Roihu LOGIN node).
#
#   bash /projappl/project_2009907/sketch_flow/07_experiments/final_runs/submit_all.sh            # all groups
#   bash .../submit_all.sh train sweep                                                       # some groups
#   DRY_RUN=1 bash .../submit_all.sh                                                         # print, submit nothing
#
# Groups (dependencies are set automatically; every job runs inside job_tracked.sh, which records wall
# time, GPU use, GPU memory, power/energy and host memory into results/final_runs/resources/):
#
#   train     Stage-2 variants from E2, 10k steps each, 2 chained 12 h segments (resume from last.pt):
#               T1C   run C, between T1 and run B: lr 3e-5, dir = supcon = 1.5, con = 0.75
#               T1N   T1 with instance-normalised content loss (structure only, no pull to A's colours)
#               L_dc  loss ablation dir + con        L_sc  supcon + con        L_ds  dir + supcon (no content)
#   sweep     validation step sweep of each new run (E2, 2k … 10k), notebook 09 → choose by the rule below
#   infer     inference ablation of T1 and E2 on validation: guidance 1.5 / 2 / 3, Euler steps 1 / 5 / 10 / 50
#   stage1    Stage-1 design ablations (abl_*, main_b2) on test: prompt following (09) + evaluation suite
#             (reconstruction, LPIPS, SSIM, FID, Gram) — plus the suite for E2, T1, D010
#   test      final test table, notebook 09: E2, T1, run B, run C, T1N, three loss ablations, D010, TxST
#   benchmark 50 × 50 benchmark: plan + T1/E2 + fast baselines → CLIPStyler array → report
#
# Selection rule (decide BEFORE looking at the sweeps; write it in the thesis):
#   highest validation style-swap recognition with content kept ≥ 0.75 and own-artist ≤ real paintings.
#   If a variant beats T1, rerun the benchmark with BENCH_T1="<run>:ema_final.pt" (see the end of this file).
#
# Afterwards: open 07_experiments/final_runs/11_collect_results.ipynb (tables + charts of all results,
# times and GPU resources). Job list: results/final_runs/submitted.tsv · logs: results/final_runs/logs/
# =============================================================================
set -uo pipefail
CODE=/projappl/project_2009907/sketch_flow
JOB="${CODE}/07_experiments/final_runs/job_tracked.sh"
EXP=/scratch/project_2009907/sketch_flow/experiments
FINAL=/scratch/project_2009907/sketch_flow/results/final_runs
LEDGER="${FINAL}/submitted.tsv"
SEGMENTS="${SEGMENTS:-2}"                       # 12 h training segments per Stage-2 run
mkdir -p "${FINAL}/logs" "${FINAL}/resources" /scratch/project_2009907/sketch_flow/training/logs
[[ -f "${LEDGER}" ]] || printf 'submitted\tjob_id\tgroup\tname\tdepends\tcommand\n' > "${LEDGER}"

GROUPS_WANTED=("$@")
[[ ${#GROUPS_WANTED[@]} -eq 0 ]] && GROUPS_WANTED=(train sweep infer stage1 test benchmark)
want() { [[ " ${GROUPS_WANTED[*]} " == *" $1 "* ]]; }

# sub NAME GROUP TIME DEPENDENCY [extra sbatch options ...] -- COMMAND ...   → prints the job id
sub() {
    local name=$1 group=$2 time=$3 dep=$4; shift 4
    local opts=(--parsable --job-name="${name}" --time="${time}"
                --export="HOME,CSC_ENV_INIT_NON_INTERACTIVE=yes,TRACK_GROUP=${group},TRACK_LABEL=${name}")
    [[ -n "${dep}" ]] && opts+=(--dependency="${dep}")
    while [[ $# -gt 0 && "$1" != "--" ]]; do opts+=("$1"); shift; done
    shift
    if [[ -n "${DRY_RUN:-}" ]]; then
        echo "DRY ${name}" >&2; echo "sbatch ${opts[*]} ${JOB} $*" >&2; echo "dry_${name}"; return 0
    fi
    local id
    id=$(sbatch "${opts[@]}" "${JOB}" "$@") || { echo "!! submit failed: ${name}" >&2; return 1; }
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -Iseconds)" "${id}" "${group}" "${name}" "${dep}" "$*" >> "${LEDGER}"
    echo "  ${group}: ${name} → ${id}${dep:+ (after ${dep})}" >&2
    echo "${id}"
}

ckpt_of() {   # Stage-1 checkpoint of a run: ema_0025000.pt if present, else the latest ema_*.pt
    local dir="${EXP}/$1/checkpoints"
    [[ -f "${dir}/ema_0025000.pt" ]] && { echo ema_0025000.pt; return; }
    ls "${dir}"/ema_*.pt 2>/dev/null | grep -v final | sort | tail -1 | xargs -r basename
}

TRAIN="bash -l ${CODE}/04_training/run_finetune_t1.sh"
COMPARE="bash -l ${CODE}/06_evaluation/run_compare_e2_t1.sh"
SUITE="bash -l ${CODE}/06_evaluation/run_eval.sh"
BENCH="bash -l ${CODE}/06_evaluation/run_benchmark.sh"
E2="E2:main_b2_noise:ema_0025000.pt"
T1="T1:e2ft_T1_10k:ema_final.pt"

# Stage-2 variants: label | run name | extra arguments of finetune_txst_simple.py
VARIANTS=(
    "T1C|e2ft_T1C_10k|--lr 3e-5 --weights dir=1.5,supcon=1.5,con=0.75"
    "T1N|e2ft_T1N_10k|--content-norm instance"
    "L_dc|e2ft_T1_dircon_10k|--losses dir,con"
    "L_sc|e2ft_T1_supconcon_10k|--losses supcon,con"
    "L_ds|e2ft_T1_dirsupcon_10k|--losses dir,supcon"
)
declare -A TRAIN_DONE                # label → afterany:<last segment>

# ── train ────────────────────────────────────────────────────────────────────
if want train; then
    echo "== train (${SEGMENTS} × 12 h per run)"
    for v in "${VARIANTS[@]}"; do
        IFS='|' read -r LABEL RUN EXTRA <<< "${v}"
        if [[ -f "${EXP}/${RUN}/checkpoints/ema_final.pt" ]]; then echo "  ${RUN}: finished already"; continue; fi
        DEP=""
        for SEG in $(seq 1 "${SEGMENTS}"); do
            # shellcheck disable=SC2086
            ID=$(sub "tr_${LABEL}_s${SEG}" train 12:00:00 "${DEP}" -- ${TRAIN} --run-name "${RUN}" --steps 10000 ${EXTRA})
            DEP="afterany:${ID}"
        done
        TRAIN_DONE[${LABEL}]="${DEP}"
    done
fi

# ── sweep: validation step sweep of each new run ─────────────────────────────
if want sweep; then
    echo "== sweep (validation, 6 sketches per artist)"
    for v in "${VARIANTS[@]}"; do
        IFS='|' read -r LABEL RUN EXTRA <<< "${v}"
        MODELS="${E2}"
        for K in 2 4 6 8; do MODELS+=",${LABEL}@${K}k:${RUN}:ema_000${K}000.pt"; done
        MODELS+=",${LABEL}@10k:${RUN}:ema_final.pt"
        sub "sw_${LABEL}" sweep 05:00:00 "${TRAIN_DONE[${LABEL}]:-}" -- ${COMPARE} "${MODELS}" 1.0 val 6 > /dev/null
    done
fi

# ── infer: guidance and number of Euler steps (T1 and E2, validation) ───────
if want infer; then
    echo "== infer (validation, 6 sketches per artist)"
    for G in 1.5 2.0 3.0; do
        sub "inf_g${G}" infer 04:00:00 "" -- ${COMPARE} "${E2},${T1}" "${G}" val 6 > /dev/null
    done
    for N in 1 5 10 25 50; do        # 25 = reference; images exist, the notebook then only measures speed
        sub "inf_n${N}" infer 04:00:00 "" -- env COMPARE_NFE="${N}" ${COMPARE} "${E2},${T1}" 1.0 val 6 > /dev/null
    done
fi

# ── stage1: Stage-1 design ablations + evaluation suite ─────────────────────
if want stage1; then
    echo "== stage1"
    SETUP=$(sub ev_setup stage1 00:15:00 "" --partition=gputest -- ${SUITE} install)
    for R in main_b2_noise e2ft_T1_10k; do
        C=$([[ ${R} == main_b2_noise ]] && echo ema_0025000.pt || echo ema_final.pt)
        L=$([[ ${R} == main_b2_noise ]] && echo E2 || echo T1)
        sub "suite_${L}" stage1 03:00:00 "afterok:${SETUP}" -- ${SUITE} --run "${R}" --checkpoint "${C}" --label "${L}" > /dev/null
    done
    if [[ -f "${EXP}/e2ft_D010/checkpoints/ema_best.pt" ]]; then
        sub suite_D010 stage1 03:00:00 "afterok:${SETUP}" -- ${SUITE} --run e2ft_D010 --checkpoint ema_best.pt --label D010 > /dev/null
    fi
    for R in main_b2 abl_notext abl_nosketch abl_detail abl_patch4 abl_sigma05 abl_small; do
        C=$(ckpt_of "${R}")
        if [[ -z "${C}" ]]; then echo "  ${R}: no checkpoint in ${EXP}/${R}/checkpoints – skipped"; continue; fi
        sub "s1pf_${R}" stage1 03:00:00 "" -- ${COMPARE} "${E2},${R}:${R}:${C}" 1.0 test 10 > /dev/null
        sub "suite_${R}" stage1 03:00:00 "afterok:${SETUP}" -- ${SUITE} --run "${R}" --checkpoint "${C}" --label "${R}" > /dev/null
    done
fi

# ── test: one final table on the test split ──────────────────────────────────
if want test; then
    echo "== test (after all Stage-2 runs)"
    DEPS=""
    for LABEL in "${!TRAIN_DONE[@]}"; do DEPS+="${DEPS:+,}${TRAIN_DONE[${LABEL}]#afterany:}"; done
    MODELS="${E2},${T1},RunB:e2ft_T1s_10k:ema_final.pt"
    for v in "${VARIANTS[@]}"; do IFS='|' read -r LABEL RUN EXTRA <<< "${v}"; MODELS+=",${LABEL}:${RUN}:ema_final.pt"; done
    [[ -f "${EXP}/e2ft_D010/checkpoints/ema_best.pt" ]] && MODELS+=",D010:e2ft_D010:ema_best.pt"
    MODELS+=",TxST:txst:wikiart_all"
    sub test_all test 10:00:00 "${DEPS:+afterany:${DEPS}}" -- ${COMPARE} "${MODELS}" 1.0 test 10 > /dev/null
fi

# ── benchmark: 50 × 50 ───────────────────────────────────────────────────────
if want benchmark; then
    echo "== benchmark (T1 = ${BENCH_T1:-e2ft_T1_10k:ema_final.pt})"
    ENVB=(env BENCH_T1="${BENCH_T1:-e2ft_T1_10k:ema_final.pt}")
    B1=$(sub bench_ours_base benchmark 12:00:00 "" --mem=128G -- "${ENVB[@]}" ${BENCH} ours baselines)
    B2=$(sub bench_clipstyler benchmark 02:00:00 "afterok:${B1}" --array=0-49%10 --cpus-per-task=8 --mem=48G \
         --output="${FINAL}/logs/%x_%A_%a.out" --error="${FINAL}/logs/%x_%A_%a.err" \
         -- python "${CODE}/05_inference/run_benchmark_baselines.py" --method clipstyler --styles array)
    sub bench_report benchmark 04:00:00 "afterany:${B2}" --mem=128G -- "${ENVB[@]}" ${BENCH} report > /dev/null
fi

echo
echo "Submitted jobs: ${LEDGER}"
echo "Queue:          squeue --me"
echo "Logs:           ${FINAL}/logs/  (tail -f <name>_<jobid>.out)"
echo "Resources:      ${FINAL}/resources/jobs.jsonl"
echo "If a Stage-2 variant beats T1 on validation, rerun the benchmark for it:"
echo "  BENCH_T1=<run>:ema_final.pt bash $0 benchmark"
