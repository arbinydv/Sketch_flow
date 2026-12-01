# 07 · Experiment runs

| Folder | Purpose |
|---|---|
| `baselines/` | `setup_baselines.sh` clones and prepares the compared methods; `smoke_baselines.sh` tests them on one image |
| `final_runs/` | Slurm submission scripts of the thesis runs: Stage 1 model selection (`submit_stage1_v2.sh`), joint training from scratch (`submit_joint_training.sh`), the benchmark (`submit_benchmark_final.sh`), `job_tracked.sh`, which records time and energy of each job, and `11_collect_results.ipynb`. The ablation jobs are in `06_evaluation/ablation_studies/`. They are written for the CSC Roihu cluster and document the exact settings; adapt the paths and partitions for another cluster. |
| `thesis_figures/` | notebooks that draw thesis figures from saved outputs |
