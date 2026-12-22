"""Run the locked OneSheet 256px Fusion fit on a raw, aligned CT surface stack."""

import argparse
import json
from pathlib import Path

import numpy as np

from field import SIZE, predict
from field_infer import MODELS, runner, sources
from fusion import READERS, WEIGHTS, mix
from sources import fetch


def probabilities(ct):
    # Normalize and tile exactly as Field. Load one model at a time.
    keep = np.broadcast_to(True, ct.shape[1:])
    for name in READERS:
        url, sha = list(sources(name))[-1]
        path = fetch(url, MODELS / Path(url).name, sha)
        yield predict(ct, keep, [runner(path, 2)])[0].reshape(keep.shape)


def main(src, out, arm):
    config = json.loads(WEIGHTS.read_text())
    if config["readers"] != READERS:
        raise ValueError("unexpected reader order")
    ct = np.load(src, mmap_mode="r")
    if (
        ct.ndim != 3
        or ct.shape[0] != 17
        or min(ct.shape[1:]) < SIZE
        or ct.dtype != np.uint8
    ):
        raise ValueError("expected uint8 [17,H,W], both dimensions at least 256")
    if out.exists():
        raise FileExistsError(out)
    result = mix(probabilities(ct), config[arm])
    with out.open("xb") as f:
        np.save(f, result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("ct", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--arm", choices=["single", "dual"], default="dual")
    args = cli.parse_args()
    main(args.ct, args.output, args.arm)
