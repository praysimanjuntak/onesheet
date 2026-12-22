"""Choose a continuation, or neither. Each example has an anchor and two candidates."""

import argparse
import json
from pathlib import Path

import numpy as np

from bridge import links, normals
from strokes import document


def choices(xyz, ct):
    if xyz.ndim != 3 or xyz.shape[1:] != (3, 3) or not np.isfinite(xyz).all():
        raise ValueError("expected finite N x 3 x 3 XYZ triples")
    if ct.shape != (len(xyz), 3, 19, 19, 19) or ct.dtype != np.uint8:
        raise ValueError("expected uint8 N x 3 x 19 x 19 x 19 ZYX cutouts")
    pairs = np.array([[0, 1], [0, 2]]) + 3 * np.arange(len(xyz))[:, None, None]
    axis, strength = normals(ct.reshape(-1, 19, 19, 19))
    ok = links(xyz.reshape(-1, 3), pairs.reshape(-1, 2), axis, strength).reshape(-1, 2)
    return np.where(ok[:, 0] != ok[:, 1], 1 + ok[:, 1].astype("u1"), 0), ok


def choose(source, dest):
    with np.load(source, allow_pickle=False) as f:
        xyz = f["xyz"]
        picked, ok = choices(xyz, f["ct"])
        if "prior" in f:
            prior = f["prior"]
            if prior.shape != picked.shape or not np.isin(prior, [0, 1, 2]).all():
                raise ValueError("expected one prior decision 0, 1 or 2 per fork")
            # The hybrid replaces a decision; it never extends the existing coverage.
            picked = np.where((prior != 0) & (picked != 0), picked, prior).astype("u1")
    selected = [(f"fork-{i}", xyz[i, [0, picked[i]]]) for i in np.flatnonzero(picked)]
    dest.mkdir(parents=True, exist_ok=False)
    np.savez(dest / "choices.npz", choice=picked, passed=ok)
    (dest / "onesheet_links.json").write_text(
        json.dumps(document(selected), allow_nan=False) + "\n"
    )
    print(f"{len(selected)} selected; {len(xyz) - len(selected)} abstentions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source",
        type=Path,
        help="NPZ with xyz (N,3,3) and ct (N,3,19,19,19), 9.6 micron voxels",
    )
    parser.add_argument(
        "dest", type=Path, help="new directory for decisions and VC3D proposals"
    )
    args = parser.parse_args()
    choose(args.source, args.dest)
