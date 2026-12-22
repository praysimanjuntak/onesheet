"""The mesh checker as a standalone kit, plus its markers for the 237 SwitchBench meshes."""

import json
from pathlib import Path

from bridge import HOME
from bundle import DIST
from rescue_bundle import build
from sources import digest


def main():
    DIST.mkdir(parents=True, exist_ok=True)
    markers = []
    for tier in ("strict", "review"):
        merged = {}
        for subset in ("v0", "new"):
            part = json.loads((HOME / f"switch/step-{subset}-{tier}.json").read_text())
            merged |= {k: v for k, v in part.items() if v or k not in merged}
        path = DIST / f"onesheet-switches-{tier}.json"
        path.write_text(json.dumps(merged) + "\n")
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
                "switches.py",
                "results/step.png",
                "results/step.json",
                "results/step-bands.json",
                "results/held.json",
            )
        ],
        markers,
    )


if __name__ == "__main__":
    main()
