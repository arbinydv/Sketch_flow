# 02 · Data preparation

Run the notebooks in order after downloading WikiArt (and MS-COCO, optionally). Outputs go to `$SKETCHFLOW_SCRATCH/data/`.

| Notebook | Step | Output |
|---|---|---|
| `02_wikiart_subset_10k.ipynb` | select 10 movements and the 5 most represented artists each (47 artists, 50 prompts); centre-crop to 512 × 512 | 10,524 paintings |
| *(sketches: `01_sketch_extraction/aniLines_sketch/03_anilines_full_extraction.ipynb`)* | basic and detail sketch per painting | |
| `03_build_wikiart_sketch.ipynb` | remove near-blank detail sketches, 80/10/10 split | 10,397 pairs: 8,299 / 1,049 / 1,049 |
| `04_precompute_latents_clip.ipynb` | SD-VAE latents of paintings and sketches, CLIP ViT-L/14 embeddings of the 50 prompts | `wikiart_sketch/latents/{train,val,test}.pt`, `clip_text.pt` |
| `05_prepare_mscoco_sketches.ipynb` | photographs for the generalisation test | `mscoco_sketch/` |
