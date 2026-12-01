"""Standard first cell for SketchFlow notebooks on CSC Roihu.

Every notebook starts with::

    import sys
    sys.path.insert(0, "/projappl/project_2009907/sketch_flow/08_scripts")
    from notebook_setup import setup_notebook
    setup_notebook()

This makes the project modules importable, shows log messages, reloads
edited ``.py`` files automatically, fixes the random seed and prints where
the notebook is running.
"""

from __future__ import annotations

import logging
import os
import random
import socket
import sys
from pathlib import Path

_UTILS_DIR = Path(__file__).resolve().parent
if str(_UTILS_DIR) not in sys.path:
    sys.path.insert(0, str(_UTILS_DIR))

from project_paths import CODE_ROOT, DATA_ROOT  # noqa: E402

STAGE_DIRS = (
    "01_sketch_extraction", "02_preprocessing", "03_models", "04_training",
    "05_inference", "06_evaluation", "07_experiments",
)


def setup_notebook(seed: int = 42) -> None:
    """Prepare a notebook session (paths, logging, autoreload, seed).

    Args:
        seed: Random seed for ``random`` and ``numpy``.
    """
    # 1. All stage folders importable, e.g. `from wikiart_subset import ...`
    for stage in STAGE_DIRS:
        stage_path = str(CODE_ROOT / stage)
        if stage_path not in sys.path:
            sys.path.insert(0, stage_path)

    # 2. Show INFO messages from project modules in the notebook.
    logging.basicConfig(level=logging.INFO, force=True,
                        format="%(levelname)s %(name)s: %(message)s")

    # 3. Pick up edits to .py modules without restarting the kernel.
    try:
        from IPython import get_ipython
        shell = get_ipython()
        if shell is not None:
            shell.run_line_magic("load_ext", "autoreload")
            shell.run_line_magic("autoreload", "2")
    except ImportError:
        pass

    # 4. Reproducibility.
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass

    # 5. Where am I running?
    print(f"host       {socket.gethostname()}")
    print(f"slurm job  {os.environ.get('SLURM_JOB_ID', '-')}")
    print(f"cpus       {os.environ.get('SLURM_CPUS_PER_TASK', os.cpu_count())}")
    print(f"code root  {CODE_ROOT}")
    print(f"data root  {DATA_ROOT}")