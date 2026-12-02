"""Make a small inference-only copy of a training checkpoint (run on CSC, then download it).

A training checkpoint holds model + EMA + optimizer state (~2 GB)
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "08_scripts"))
from sketchflow.paths import EXPERIMENT_DIR  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run")
    parser.add_argument("--checkpoint", default="ema_0100000.pt")
    args = parser.parse_args()

    source = EXPERIMENT_DIR / args.run / "checkpoints" / args.checkpoint
    state = torch.load(source, map_location="cpu", weights_only=False)
    light = {"ema": {k: v.half() if v.is_floating_point() else v for k, v in state["ema"].items()},
             "config": state["config"], "step": state["step"], "exported_from": str(source)}
    target = source.with_suffix(".light.pt")
    torch.save(light, target)
    print(f"{source.name} ({source.stat().st_size / 1e9:.2f} GB) → {target} ({target.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
