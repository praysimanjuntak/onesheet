"""Grown patches against follow_sheet.py, from the same places on the same hand-traced fibres.

compare_walks.py OUT.json FOLLOW.json [FOLLOW.json ...]    (what follow_fibres.py wrote for the starts of patch_walks.py)
"""

import json
import sys
from pathlib import Path

import numpy as np


def main():
    out, *files = map(Path, sys.argv[1:])
    rows = [r for f in files for r in json.loads(f.read_text())["starts"]]
    names = sorted({r["fibre"] for r in rows})
    # One row per walk: the fibre, still on after 1 mm: patch, follower. And after 0.5 mm.
    walks = [
        [names.index(r["fibre"]), *(float(v) >= mm for mm in (0.5, 1) for v in (a, b))]
        for r in rows
        for a, b in zip((r["patch_mm_on"], r["patch_mm_back"]), r["mm"])
    ]
    fibre, *on = np.array(walks).T
    on = np.array(on, float)
    rng = np.random.default_rng(1)
    result = {"starts": len(rows), "fibres": len(names), "walks": len(walks)}
    for name, (patch, follow) in (("0.5 mm", on[:2]), ("1 mm", on[2:])):
        gains = []
        for _ in range(4000):  # whole fibres
            drawn = rng.choice(len(names), len(names))
            keep = np.concatenate([np.flatnonzero(fibre == k) for k in drawn])
            gains.append((follow - patch)[keep].mean())
        interval = np.percentile(gains, [2.5, 97.5]).round(3).tolist()
        result[f"still on after {name}"] = {
            "patch": round(patch.mean(), 3),
            "follow_sheet": round(follow.mean(), 3),
            "95% interval of the difference": interval,
        }
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
