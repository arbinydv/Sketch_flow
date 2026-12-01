#!/bin/bash
# =============================================================================
# SketchFlow · Stage 1 v2: a better base model (run on a Roihu LOGIN node).
#
# Finding: E2 is the 25k checkpoint of a 100k cosine schedule (learning rate still ≈ 0.85e-4 there), and held-out
# quality falls after 25k (overfitting on 8 299 pairs). Two standard remedies, each a full Stage 1 run with exactly
# E2's settings otherwise (σ = 1, both sketches, DiT-B/2, lr 1e-4, warm-up 1k, batch 32, EMA 0.9999):
#   s1_cos30k        cosine schedule that ENDS at 30k (properly annealed short training)          ≈ 1.1 h
#   s1_cos30k_flip   + horizontal-flip augmentation of painting and sketch latents together        ≈ 1.1 h
#   s1_cos50k_flip   flip augmentation with a longer schedule (augmentation may delay overfitting) ≈ 1.9 h
# Every run keeps an EMA snapshot every 5k steps. Each snapshot is scored on the VALIDATION split (reconstruction
# setting of evaluate_suite.py: FID, KID, LPIPS, SSIM, CLIP; 1 049 pairs), together with E2 at 25k and 50k.
# Selection rule (fixed now): lowest validation reconstruction FID; LPIPS breaks ties. The winner gets the T1 recipe.
#
#   bash /projappl/project_2009907/sketch_flow/07_experiments/final_runs/submit_stage1_v2.sh
# Table afterwards: see the end of this file.
# =============================================================================
set -uo pipefail
C=/projappl/project_2009907/sketch_flow
J="${C}/07_experiments/final_runs/job_tracked.sh"
EXP=/scratch/project_2009907/sketch_flow/experiments
E="HOME,CSC_ENV_INIT_NON_INTERACTIVE=yes,TRACK_GROUP=stage1v2"
EVAL="bash -l ${C}/06_evaluation/run_eval.sh"

declare -A EXTRA=( [s1_cos30k]="--steps 30000" [s1_cos30k_flip]="--steps 30000 --hflip"
                   [s1_cos50k_flip]="--steps 50000 --hflip" )
for R in s1_cos30k s1_cos30k_flip s1_cos50k_flip; do
    # shellcheck disable=SC2086
    T=$(sbatch --parsable --job-name="tr_${R}" --time=03:00:00 --export="${E},TRACK_LABEL=tr_${R}" "${J}" \
        bash -l "${C}/04_training/run_stage1.sh" --run-name "${R}" --source-noise 1.0 --keep-ema-every 5000 ${EXTRA[$R]})
    sbatch --dependency="afterok:${T}" --job-name="val_${R}" --time=02:00:00 --export="${E},TRACK_LABEL=val_${R}" "${J}" \
        bash -lc "for f in ${EXP}/${R}/checkpoints/ema_*.pt; do c=\$(basename \$f .pt); \
                  ${EVAL} --run ${R} --checkpoint \$c.pt --label ${R}_\${c}_val --settings recon --recon-split val; done" \
        > /dev/null
    echo "  ${R}: training ${T}, validation scoring queued after it"
done

# references on the same validation split: E2 at 25k (current base) and 50k
sbatch --job-name=val_E2 --time=01:00:00 --export="${E},TRACK_LABEL=val_E2" "${J}" \
    bash -lc "for c in ema_0025000 ema_0050000; do \
              ${EVAL} --run main_b2_noise --checkpoint \$c.pt --label E2_\${c}_val --settings recon --recon-split val; done" \
    > /dev/null
echo "  E2 references queued"
squeue --me

cat <<'EOF'

When all val_* jobs are done, print the selection table:
python3 - <<'PY'
import json
from pathlib import Path
rows = []
for f in sorted(Path("/scratch/project_2009907/sketch_flow/results/eval_suite").glob("*_val/summary.json")):
    r = json.loads(f.read_text())["recon"]
    rows.append((r["fid"], f.parent.name, r["lpips"], r["ssim"], r.get("clip_to_target", 0)))
print(f"{'label':40s} {'FID':>7s} {'LPIPS':>7s} {'SSIM':>7s} {'CLIP':>6s}")
for fid, name, lp, ss, cl in sorted(rows):
    print(f"{name:40s} {fid:7.1f} {lp:7.3f} {ss:7.3f} {cl:6.1f}")
PY
EOF
