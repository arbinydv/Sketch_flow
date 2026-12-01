# 06 · Evaluation

Five metrics are used throughout: FID (realism), Gram-based style loss and CLIP-Score (stylisation), LPIPS and Sobel-edge SSIM (content). Validation data is used for ablations, test data only for the final comparison.

| File / folder | Purpose |
|---|---|
| `10_benchmark_50x50.ipynb` | builds the benchmark plan (50 test contents × 50 prompts) and paints it with SketchFlow |
| `run_benchmark.sh`, `run_benchmark_clipstyler.sh` | Slurm jobs that paint the plan with the baselines |
| `five_metric_evaluation_sketchflow_v2.ipynb`, `run_five_metric_evaluation_sketchflow_v2.sh` | the five metrics with paired 95 % intervals and bootstrap FID |
| `evaluate_suite.py`, `run_eval.sh` | metric functions and validation scoring used during training |
| `final_test/` | comparison with all baselines, CLIP t-SNE, visual comparison grids (test split) |
| `ablation_studies/` | losses, conditioning and inputs (Stage 1), guidance scale and steps, sketch extractors, latent vs pixel cost (validation split) |
| `coco_style_transfer_7_artists_sketchflow_v2.ipynb` | MS-COCO photographs with trained and unseen artists |
