"""v0.16 on patches SwitchBench never labelled, with its own builder's key and unmodified scorer.

Usage: fresh_score.py KEY.json PATCHES_DIR [TUNING_PATCHES_DIR]
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from slip import between, confidence, kept_steps, trusted
from slip_field import lasagna
from sources import digest
from step_score import official

PLAN = Path(__file__).with_name("fresh_protocol.json")
RULES = {
    "v0.11": ("spike", 19),
    "v0.15": ("kept", 12.82),
    "v0.16": ("sure", 12.82),
    "v0.16 review": ("sure", 11.9),
}


def table(bench, maps, names):
    """Every rule on these patches, with its gain over v0.11 on the same patches."""
    out, base = {}, None
    for rule, (score, cutoff) in RULES.items():
        row, rows, markers = official(bench, maps[score], cutoff, names, {}, base)
        base = base or rows
        out[rule] = {k: v for k, v in row.items() if k not in ("abrupt", "gradual")}
        if rule == "v0.16" and len(names) == len(bench.patches):
            Path("results/fresh-alarms.json").write_text(json.dumps(markers) + "\n")
    return out


def main(key, patches, tuning=None):
    from tools.switchbench_kit.corpus import load_benchmark
    from tools.switchbench_kit.geometry import load_tifxyz

    plan, bench = json.loads(PLAN.read_text()), load_benchmark(key, patches)
    maps = {"spike": {}, "kept": {}, "sure": {}}
    for name, points, normals, density in lasagna(bench.geometry):
        kept = kept_steps(points, normals, density)
        maps["spike"][name] = confidence(points, normals)
        maps["kept"][name] = kept
        maps["sure"][name] = between(
            kept, trusted(points, normals) & np.isfinite(density)
        )
    names = sorted(bench.patches)
    result = {
        "protocol_sha256": digest(PLAN),
        "key_sha256": digest(Path(key)),
        "source": bench.raw["source"],
        "patches": len(names),
        "all": table(bench, maps, names),
    }
    if tuning:
        points = [
            load_tifxyz(p)
            for p in sorted(Path(tuning).iterdir())
            if (p / "x.tif").exists()
        ]
        tree = cKDTree(np.vstack([p[np.isfinite(p).all(2)] for p in points]))
        far = [
            n
            for n in names
            if tree.query(bench.geometry[n][np.isfinite(bench.geometry[n]).all(2)])[
                0
            ].min()
            > 100
        ]
        result["over_100_voxels_from_tuning_meshes"] = {
            "patches": len(far),
            **(table(bench, maps, far) if far else {}),
        }
    old, new, bar = result["all"]["v0.11"], result["all"]["v0.16"], plan["pass"]
    if new["events"] < bar["switches_needed"]:
        result["pass"] = "too few switches to decide"
    else:
        result["pass"] = bool(
            new["delta_and_patch_interval"]["recall_pp"][1] > 0
            and new["fa_per_100mm"] <= bar["false_alarms_per_100mm_at_most"]
        )
    Path("results/fresh.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=1))
    return old, new


if __name__ == "__main__":
    main(*sys.argv[1:])
