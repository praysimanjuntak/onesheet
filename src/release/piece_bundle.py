"""Two self-contained user assets, plus the predicted scores for reproducing the comparisons."""

import json
from pathlib import Path
from shutil import copyfile

from bundle import DIST
from piece_data import COHORTS, SCORES
from piece_gallery import main as gallery
from rescue_bundle import build
from sources import digest
from split_mesh import FLAGS, INDEX, LABELS


def main():
    DIST.mkdir(parents=True, exist_ok=True)
    if digest(SCORES) != json.loads(INDEX.read_text())["external_scores_sha256"]:
        raise ValueError("unexpected external edge scores")
    gallery()
    build(
        "onesheet-pieces",
        ["Export fitting patches"],
        [
            Path(p)
            for p in (
                "LICENSE",
                "pyproject.toml",
                "uv.lock",
                "sources.py",
                "bridge.py",
                "slip.py",
                "slip_field.py",
                "slip_protocol.json",
                "piece_io.py",
                "pieces.py",
                "split_mesh.py",
                "results/pieces-ct.png",
                "results/pieces-ordinary.png",
                "results/pieces-review.json",
                "results/pieces-external.json",
                "results/pieces-turns.json",
                "results/pieces-inputs.json",
            )
        ]
        + [INDEX, LABELS, FLAGS, COHORTS],
        [],
    )
    copyfile(SCORES, DIST / "onesheet-external.npz")
    for name in ("onesheet-pieces.html", "onesheet-external.npz"):
        path = DIST / name
        (DIST / (name + ".sha256")).write_text(f"{digest(path)}  {name}\n")


if __name__ == "__main__":
    main()
