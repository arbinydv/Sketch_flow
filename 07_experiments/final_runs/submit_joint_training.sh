#!/bin/bash
# SketchFlow joint training (04_training/train_stage2.py): ONE run from random weights that learns to
# paint the sketch (own-artist pairs, L_FM) and to paint it in the prompted artist's style (style swaps) together.
# Run on a LOGIN node; every job goes through 04_training/run_stage2.sh (1 GH200, python-pytorch).
#
#   bash submit_joint_training.sh smoke   # 20-step test on gputest: plumbing, s/it, peak memory (~15 min)
#   bash submit_joint_training.sh train   # the run: 50k steps, swaps from step 5k, 3 chained 12 h jobs
#
# All training settings are the script's defaults (see its header); only the run name is passed.
# Watch:   tail -f /scratch/project_2009907/sketch_flow/training/logs/sketchflow_joint_<jobid>.out
# Images:  /scratch/project_2009907/sketch_flow/experiments/sketchflow_joint_50k/samples/step_*.png (every 1k steps)
# Each job saves and stops before its time limit; the next one (afterany) continues from checkpoints/last.pt.
set -euo pipefail

JOB=/projappl/project_2009907/sketch_flow/04_training/run_stage2.sh
RUN=sketchflow_joint_50k

case "${1:-}" in
  smoke)
    sbatch --partition=gputest --time=00:15:00 --job-name=sketchflow_joint_smoke \
        "$JOB" --run-name sketchflow_joint_smoke --smoke
    ;;
  train)
    first=$(sbatch --parsable --job-name=sketchflow_joint "$JOB" --run-name "$RUN")
    second=$(sbatch --parsable --job-name=sketchflow_joint --dependency=afterany:${first} "$JOB" --run-name "$RUN")
    third=$(sbatch --parsable --job-name=sketchflow_joint --dependency=afterany:${second} "$JOB" --run-name "$RUN")
    echo "${RUN}: jobs ${first} -> ${second} -> ${third} (a later job exits at once if the run is already finished)"
    ;;
  *)
    sed -n '2,12p' "$0"; exit 1 ;;
esac
