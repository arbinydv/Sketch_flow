# Archive

Code from earlier stages of the thesis work that the final model does not use. It is kept for transparency, but it is not maintained and may refer to models, paths or metrics that were later replaced.

| Folder | Content |
|---|---|
| `training/` | the training scripts under their old names (`train_sketchflow.py`, `train_sketchflow_joint.py`, `run_train*.sh`), the earlier fine-tuning scripts `finetune_txst.py` (seven-loss variant) and `finetune_txst_simple.py` (three-loss T1 recipe), T1 launchers, multi-GPU joint training and an artist classifier used for an evaluation that was dropped |
| `inference/` | run comparison and style-swap notebooks of the first model (E2) |
| `evaluation/` | recognition-based checks, expert grids and training snapshots that were replaced by the five-metric evaluation |
| `runs/` | job launchers of intermediate models (T1, T1F) and their ablations |
| `sketch_extraction/` | single-image test and pilot notebooks of AniLines |
| `package/` | `probe.py`, an early CLIP probe |
| `preprocessing/` | an older copy of the WikiArt subset notebook |
| `csc_tools/` | transfer and export helpers for the CSC Roihu cluster |
| `03_models_README.md` | placeholder of an unused folder |
