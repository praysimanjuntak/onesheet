"""The mesh checker as a standalone kit, plus its markers for the 237 SwitchBench meshes."""

import shutil
from pathlib import Path

from bridge import HOME
from bundle import DIST
from rescue_bundle import build
from sources import digest


def main():
    DIST.mkdir(parents=True, exist_ok=True)
    markers = []
    for tier in ("strict", "review"):
        path = DIST / f"onesheet-switches-{tier}.json"
        shutil.copyfile(HOME / f"switch/trust-{tier}.json", path)
        path.with_suffix(".json.sha256").write_text(f"{digest(path)}  {path.name}\n")
        markers.append((path, Path(path.name)))
    build(
        "onesheet-switches",
        ["Find sheet switches"],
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
                "strokes.py",
                "strokes_protocol.json",
                "pieces.py",
                "piece_io.py",
                "slip.py",
                "slip_field.py",
                "slip_protocol.json",
                "step_protocol.json",
                "trust_protocol.json",
                "trust_extension.json",
                "recheck_protocol.json",
                "precision_protocol.json",
                "switches.py",
                "results/switches.jpg",
                "results/switches-all.jpg",
                "results/step.png",
                "results/step.json",
                "results/step-bands.json",
                "results/trust.json",
                "results/recheck.jpg",
                "results/recheck.json",
                "results/precision.json",
                "results/planted.json",
                "results/planted-wide.json",
                "results/slip-pair.json",
                "results/held.json",
            )
        ],
        markers,
    )


if __name__ == "__main__":
    main()
