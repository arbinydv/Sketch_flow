"""Project paths that work unchanged on CSC Roihu and on a local machine.

Resolution order for each root:
1. Environment variables SKETCHFLOW_PROJAPPL / SKETCHFLOW_SCRATCH (e.g. from PyCharm's .env file).
2. On CSC (the /projappl and /scratch project folders exist): the CSC paths.
3. Locally: the repository root for code, and <repo>/local_scratch for data, checkpoints and results.
"""
import os
from pathlib import Path

CSC_PROJAPPL = Path("/projappl/project_2009907/sketch_flow")
CSC_SCRATCH = Path("/scratch/project_2009907/sketch_flow")
REPO_ROOT = Path(__file__).resolve().parents[2]          # sketchflow → 08_scripts → repo root
ON_CSC = CSC_SCRATCH.exists()


def _root(variable: str, csc_path: Path, local_path: Path) -> Path:
    if os.environ.get(variable):
        return Path(os.environ[variable]).expanduser()
    return csc_path if ON_CSC else local_path


PROJAPPL_ROOT = _root("SKETCHFLOW_PROJAPPL", CSC_PROJAPPL, REPO_ROOT)
SCRATCH_ROOT = _root("SKETCHFLOW_SCRATCH", CSC_SCRATCH, REPO_ROOT / "local_scratch")

ANILINES_DIR = PROJAPPL_ROOT / "01_sketch_extraction" / "aniLines_sketch" / "AniLines-Anime-Lineart-Extractor"
TRAINING_CODE_DIR = PROJAPPL_ROOT / "04_training"

DATA_DIR = SCRATCH_ROOT / "data"
WIKIART_DIR = DATA_DIR / "wikiart_sketch"
WIKIART_LATENT_DIR = WIKIART_DIR / "latents"
MSCOCO_DIR = DATA_DIR / "mscoco_sketch"
EXPERIMENT_DIR = SCRATCH_ROOT / "experiments"
RESULTS_DIR = SCRATCH_ROOT / "results"
HF_CACHE_DIR = SCRATCH_ROOT / "hf_cache"


def set_hf_cache() -> None:
    """Keep Hugging Face downloads under the scratch root (call before importing diffusers / transformers)."""
    os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))


def default_device():
    """CUDA on CSC, Apple MPS or CPU locally."""
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def describe() -> str:
    """One line for logs: where the code thinks it is running."""
    return f"{'CSC' if ON_CSC else 'local'} | code {PROJAPPL_ROOT} | data {SCRATCH_ROOT}"
