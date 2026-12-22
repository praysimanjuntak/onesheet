"""Recompute the public ink strip proposals from their endpoint cutouts on CPU."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from bridge import HOME, links, normals
from strokes import cut, document


def replay(folder, output):
    with (
        np.load(folder / "strokes.npz") as data,
        np.load(folder / "paths.npz") as saved,
    ):
        xyz = data["xyz"]
        if not np.array_equal(xyz, saved["xyz"]):
            raise ValueError("the CT coordinates do not match the path order")
        arms = np.split(xyz, saved["ends"][:-1] + 1)
        paths = list(zip(saved["names"].tolist(), arms, strict=True))
        ok = links(xyz, saved["pairs"], *normals(data["ct"]))
        if not np.array_equal(ok, saved["keep"]):
            raise ValueError("link decisions differ from the reference")
    result = document(cut(paths, ok))
    raw = json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n"
    expected = json.loads(Path("results/strokes.json").read_text())["file_sha256"]
    if hashlib.sha256(raw.encode()).hexdigest() != expected:
        raise ValueError("VC3D output differs from the reference")
    with np.load(folder / "review.npz") as checks:
        eligible = checks["supported"] & ~checks["contradictory"]
    result = document(cut(paths, ok & eligible))
    if result != json.loads((folder / "onesheet_supported.json").read_text()):
        raise ValueError("reference-supported strips differ")
    if output:
        with output.open("x") as f:
            json.dump(result, f, separators=(",", ":"), allow_nan=False)
            f.write("\n")
    print(
        f"{len(paths)} paths, {int(ok.sum())}/{len(ok)} links passed; {len(result['collections'])} strips reproduced"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write a separate VC3D JSON file")
    replay(HOME, parser.parse_args().output)
