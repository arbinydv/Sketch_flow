# 04 · Training

| File | Purpose |
|---|---|
| `train_stage1.py` | **Stage 1**: flow matching from the sketch to its own painting. Also defines the velocity network (`SketchFlowDiT`) and the Euler sampler, which the `sketchflow` package and Stage 2 import. |
| `train_stage2.py` | **Stage 2**: style-swap fine-tuning with the four losses (directional, supervised contrastive, style, content), started from the Stage 1 weights with `--init checkpoint`. With `--init scratch` it trains both stages in one run, which is the training-strategy ablation. |
| `common.py` | parts shared by Stage 2 and `06_evaluation/evaluate_suite.py`: paths, the frozen VAE, CLIP and VGG-19 networks, banks of real paintings, image and feature helpers, learning-rate schedule and logging |
| `run_stage1.sh`, `run_stage2.sh` | Slurm job scripts; every argument is passed on to the Python script |

```bash
python 04_training/train_stage1.py --run-name stage1 --steps 50000 --hflip --source-noise 1.0
python 04_training/train_stage2.py --run-name sketchflow_v2 --init checkpoint \
    --config-run stage1 --init-checkpoint ema_0050000.pt \
    --steps 10000 --swap-start 0 --lr 3e-5 --warmup 200 --aux-warmup 1000 --ema 0.9995 --keep-ema-every 1000
```

Each run writes `config.json`, metric CSV files, sample grids and EMA checkpoints to `$SKETCHFLOW_SCRATCH/experiments/<run-name>/`, and continues from `checkpoints/last.pt` when it is started again with the same `--run-name`. The thesis model is the Stage 2 EMA after 3,000 steps (`ema_0003000.pt`).
