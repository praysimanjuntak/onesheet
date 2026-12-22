"""Distribute predictions and public CT, not source patches, annotations or fitted models."""

from pathlib import Path
from shutil import copyfile

from bridge import HOME
from bundle import DIST
from rescue_bundle import build
from sources import digest

if __name__ == "__main__":
    DIST.mkdir(parents=True, exist_ok=True)
    for filename in ("onesheet_alarms.json", "onesheet_supported.json"):
        out = DIST / filename
        copyfile(HOME / filename, out)
        (DIST / (filename + ".sha256")).write_text(f"{digest(out)}  {filename}\n")
    shared = [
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
    ]
    for name, specific, data in [
        (
            "cuts",
            [
                "cuts.py",
                "pieces.py",
                "piece_io.py",
                "slip.py",
                "slip_field.py",
                "slip_score.py",
                "slip_protocol.json",
                "slip_followup.json",
                "split_paths.py",
                "results/slip.png",
                "results/cut-control.json",
                "results/slip.json",
                "results/slip-followup.json",
                "results/slip-bands.json",
                "results/sheetfit.json",
            ],
            ["cuts.npz", "cuts.json", "onesheet_alarms.json"],
        ),
        (
            "strokes",
            [
                "choose.py",
                "replay_strokes.py",
                "results/strokes.json",
                "results/bridge.json",
                "results/forks.json",
                "results/forks-fr20-s1.json",
                "results/forks-fr20-s2.json",
                "results/fork-budget.json",
                "results/transfer-forks.json",
                "results/forks.png",
            ],
            ["strokes.npz", "paths.npz", "review.npz", "onesheet_supported.json"],
        ),
    ]:
        build(
            "onesheet-" + name,
            ["Apply edge cuts" if name == "cuts" else "Replay supported ink paths"],
            [Path(p) for p in shared + specific] + [HOME / p for p in data],
            [],
        )
