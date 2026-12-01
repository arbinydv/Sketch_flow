"""Central path configuration for the SketchFlow project on CSC Roihu.

Code lives on ProjAppl, heavy data and outputs on Scratch. Import paths from
here instead of hard-coding them::

    from project_paths import DATA_DIR, WIKIART_RAW_DIR

For local tests the two roots can be overridden with the environment
variables ``SKETCHFLOW_CODE_ROOT`` and ``SKETCHFLOW_DATA_ROOT``.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ID = "2009907"

# Roots
CODE_ROOT = Path(os.environ.get(
    "SKETCHFLOW_CODE_ROOT", f"/projappl/project_{PROJECT_ID}/sketch_flow"))
DATA_ROOT = Path(os.environ.get(
    "SKETCHFLOW_DATA_ROOT", f"/scratch/project_{PROJECT_ID}/sketch_flow"))

# Data & outputs (Scratch)
DATA_DIR = DATA_ROOT / "data"
EXPERIMENTS_DIR = DATA_ROOT / "experiments"
INFERENCE_DIR = DATA_ROOT / "inference"
PREPROCESSING_DIR = DATA_ROOT / "preprocessing"
RESULTS_DIR = DATA_ROOT / "results"
TRAINING_DIR = DATA_ROOT / "training"
LOGS_DIR = PREPROCESSING_DIR / "logs"

# WikiArt
WIKIART_RAW_DIR = DATA_DIR / "wikiart_artgan" / "wikiart"   # unpacked download
WIKIART_SUBSET_DIR = DATA_DIR / "wikiart_subset_512"         # Stage 1 output
WIKIART_SKETCH_DIR = DATA_DIR / "wikiart_sketch" / "datasets"


if __name__ == "__main__":
    for name in ("CODE_ROOT", "DATA_ROOT", "WIKIART_RAW_DIR", "WIKIART_SUBSET_DIR"):
        print(f"{name:<20} {globals()[name]}")