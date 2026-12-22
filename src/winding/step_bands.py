"""Reviewed bands: every marker counts as false. Which detector finds more switches per marker?"""

import json
from pathlib import Path

import numpy as np

from bridge import HOME
from slip import confidence, kept_steps, ranked
from slip_bands import load as bands
from slip_field import lasagna
from slip_followup import group
from slip_score import load
from step_score import PROTOCOL


def main():
    from tools.switchbench_kit.alarms import from_xyz
    from tools.switchbench_kit.scoring import score

    grids, areas = bands()
    marks = {"kept": [], "released": []}
    for _, points, normals, rho in lasagna(grids):
        for name, maps in (
            ("kept", kept_steps(points, normals, rho)),
            ("released", confidence(points, normals)),
        ):
            marks[name].append(ranked(points, maps, 6)[1])
    area = sum(areas.values())
    pooled = {k: np.sort(np.concatenate(v))[::-1] for k, v in marks.items()}
    result = {
        "note": "Added after the frozen test passed; not part of its decision.",
        "area_cm2": area,
        "released_at_19": {
            k: int((m >= 19).sum()) for k, m in zip(grids, marks["released"])
        },
    }
    bench, _, maps = load()
    strata = json.loads(
        (
            HOME / "switch/results/switchbench_natural_v1_leaderboard/strata_sf.json"
        ).read_text()
    )
    added = {
        e["patch"]
        for t in ("events", "negatives")
        for e in bench.raw[t]
        if e["subset"] == "new" and e["status"] == "confirmed"
    }
    for name, cutoff in json.loads(PROTOCOL.read_text())["cutoffs"].items():
        n = int((pooled["kept"] >= cutoff).sum())
        # The released cutoff that raises as many markers on the same bands.
        same = float(pooled["released"][n - 1])
        markers = {
            k: ranked(bench.geometry[k], v, same)[0].tolist() for k, v in maps.items()
        }
        result[name] = {
            "markers": {
                k: int((m >= cutoff).sum()) for k, m in zip(grids, marks["kept"])
            },
            "projected_fa_per_100mm": round(2 * n / area, 4),
            "released_cutoff_with_as_many": round(same, 3),
            "released_there_on_added_patches": group(
                score(bench, from_xyz(bench, markers)), added, None, strata
            ),
        }
    Path("results/step-bands.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
