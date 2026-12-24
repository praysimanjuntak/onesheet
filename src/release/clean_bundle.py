"""The cutter for spiral fits as a standalone kit."""

from pathlib import Path

from bundle import DIST
from rescue_bundle import build


def main():
    DIST.mkdir(parents=True, exist_ok=True)
    build(
        "onesheet-clean",
        ["Cut traces for a spiral fit"],
        [
            Path(p)
            for p in (
                "LICENSE",
                "pyproject.toml",
                "uv.lock",
                "sources.py",
                "bridge.py",
                "bridge_protocol.json",
                "frontier.py",
                "frontier_protocol.json",
                "pieces.py",
                "piece_io.py",
                "slip.py",
                "slip_field.py",
                "slip_protocol.json",
                "step_protocol.json",
                "held_protocol.json",
                "fit_pieces.py",
                "fit_window.py",
                "fit_pool.py",
                "clean_mesh.py",
                "results/cut.jpg",
                "results/fit-pairs.json",
                "results/fit-other.json",
                "results/fit-wraps.json",
                "results/independent-check.jpg",
            )
        ],
        [],
    )


if __name__ == "__main__":
    main()
