# 08 · Package and helper scripts

`sketchflow/` is the shared Python package, installed with `pip install -e .` from the repository root:

| Module | Purpose |
|---|---|
| `paths.py` | data, checkpoint and results folders (`SKETCHFLOW_SCRATCH`, `SKETCHFLOW_PROJAPPL`) |
| `preprocess.py` | load any image, centre crop and resize to 512 × 512 |
| `sketch.py` | AniLines basic and detail sketches |
| `encoders.py` | SD-VAE latents and CLIP prompt embeddings |
| `model.py` | load trained weights (a file path or a run folder) and sample |
| `pipeline.py` | image → sketches → latents → stylised paintings; also a command-line tool |
| `metrics.py` | CLIP scorer and metric helpers |

| Script | Purpose |
|---|---|
| `run_notebook_gpu.sh` | run a notebook as a Slurm GPU job |
| `run_wikiart_sketch_extraction.sh` | sketch extraction as a Slurm job |
| `setup_txst.sh` | prepare the TxST baseline |
| `notebook_setup.py`, `project_paths.py` | path setup used by older notebooks |
