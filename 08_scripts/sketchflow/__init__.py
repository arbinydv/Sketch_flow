"""SketchFlow shared library: the same preprocessing, sketches and encoders for data preparation,
training data and inference.

Import from any notebook or script:

    from sketchflow.pipeline import SketchFlowPipeline     # after `pip install -e .` in the repository
    pipe = SketchFlowPipeline(checkpoint="sketchflow_v2_final_ema.pt")

Modules
    paths       standard project paths (projappl / scratch)
    preprocess  load any image, size checks, centre crop + resize to 512 px
    sketch      AniLines basic + detail extraction (identical to the WikiArt extraction)
    encoders    SD-VAE latents and CLIP prompt embeddings (identical to the precompute notebook)
    model       load a trained run and sample from it
    pipeline    image → sketches → latents → stylised paintings, in one object
"""

__version__ = "0.1.0"
