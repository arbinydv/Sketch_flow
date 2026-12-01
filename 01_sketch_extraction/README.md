# 01 · Sketch extraction

SketchFlow uses the [AniLines](https://github.com/zhenglinpan/AniLines-Anime-Lineart-Extractor) line-art model in two modes: **basic** (outlines plus light and dark masses) and **detail** (contours and interior lines).

| File | Purpose |
|---|---|
| `aniLines_sketch/setup_anilines.sh` | clones AniLines (pinned commit in `anilines_commit.txt`) and downloads its weights next to this script |
| `aniLines_sketch/03_anilines_full_extraction.ipynb` | extract basic and detail sketches for the whole WikiArt subset |

For a single new image you do not need these notebooks: `sketchflow.pipeline.SketchFlowPipeline.prepare()` runs the same extraction.
