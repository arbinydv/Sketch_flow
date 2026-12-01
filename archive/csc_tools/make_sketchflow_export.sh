#!/bin/bash
# Pack the minimum needed to run (and retrain Stage 2 of) SketchFlow later.
# Run on Roihu from a login node:  bash make_sketchflow_export.sh
# Nothing is deleted; only copies are packed.
set -euo pipefail
PROJ=/projappl/project_2009907/sketch_flow
SCR=/scratch/project_2009907/sketch_flow
OUT=$SCR/export
mkdir -p "$OUT"
LIST=$OUT/file_list.txt; : > "$LIST"

add() { for f in "$@"; do [ -e "$f" ] && echo "$f" >> "$LIST" || echo "  missing (skipped): $f"; done; }

# 1) code, without caches
find "$PROJ" -type f ! -path "*/__pycache__/*" ! -path "*/.ipynb_checkpoints/*" ! -name "*.pyc" >> "$LIST"

# 2) final model and the Stage 1 start: one EMA checkpoint each + settings and logs
for run in sketchflow_warm_10k s1_cos50k_flip; do
  find "$SCR/experiments/$run" -maxdepth 2 -type f \( -name "*.json" -o -name "*.csv" -o -name "*.out" -o -name "*.txt" -o -name "*.log" \) >> "$LIST"
done
add "$SCR/experiments/sketchflow_warm_10k/checkpoints/ema_0003000.pt"
add "$SCR/experiments/s1_cos50k_flip/checkpoints/ema_0050000.pt"

# 3) data needed for inference and retraining: cached latents, prompt cache, split lists (no images)
find "$SCR/data/wikiart_sketch" -maxdepth 2 -type f \( -name "*.pt" -o -name "*.csv" -o -name "*.json" \) >> "$LIST"
# test-split paintings and sketches (for load_wikiart("test") without preprocessing again)
find "$SCR/data/wikiart_sketch" -type f -path "*/test/*" >> "$LIST"
find "$SCR/data/mscoco_sketch" -type f >> "$LIST"

# 4) thesis results: figures and all tables / summaries, no image folders
find "$SCR/results/thesis_figures" -type f >> "$LIST"
find "$SCR/results" -type f \( -name "*.csv" -o -name "*.md" -o -name "*.json" -o -name "*.tex" \) -size -50M >> "$LIST"

sort -u "$LIST" -o "$LIST"
echo "files: $(wc -l < "$LIST")"
echo "size before packing: $(tr '\n' '\0' < "$LIST" | du -ch --files0-from=- | tail -1)"
tar -cf "$OUT/sketchflow_essentials.tar" -T "$LIST"
ls -lh "$OUT/sketchflow_essentials.tar"
