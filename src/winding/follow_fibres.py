# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy", "tifffile", "numcodecs"]
# ///
"""How long does a surface from follow_sheet.py stay on a fibre that people traced by hand?

follow_fibres.py VOLUME FIBRES STARTS.csv OUT.json [PART PARTS]

VOLUME is the scan the fibres were traced in, FIBRES the team's folder of fibre files. STARTS.csv names a fibre and a
place on it, in full-size voxels along the fibre. From there the script walks along the fibre both ways. A walk is over
where the surface is more than 42 um away from it (4.5 voxels of 9.36 um, AndreasHad's rule).
"""

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import zoom
from scipy.spatial import cKDTree

import follow_sheet as follow

LIMIT, FARTHEST = 42.13, 2.2  # um, mm


def path(file, factor):
    """The fibre as points z y x one voxel of the level apart, and the length of a voxel step in full-size voxels."""
    points = np.array(json.loads(file.read_text())["line_points"], float)[:, ::-1]
    points = (points - (factor - 1) / 2) / factor
    along = np.linalg.norm(np.diff(points, axis=0), axis=1)
    along = np.r_[0, np.cumsum(along)]
    at = np.arange(0, along[-1], 1.0)
    return np.stack([np.interp(at, along, points[:, k]) for k in range(3)], -1)


def walks(points, at, place, valid, micron):
    """How many mm the surface stays on the fibre, forwards and backwards."""
    fine = np.stack([zoom(place[..., k], 2, order=1) for k in range(3)], -1)
    fine = fine[zoom(valid.astype(float), 2, order=1) > 0.999]
    steps = int(FARTHEST * 1000 / micron) + 1
    out = []
    for way in (points[at:][:steps], points[: at + 1][::-1][:steps]):
        off = np.flatnonzero(cKDTree(fine).query(way)[0] * micron > LIMIT)
        end = off[0] if len(off) else len(way) - 1
        out.append(round(float(end * micron / 1000), 3))
    return out


def summary(rows):
    """Median length, and the share of the walks that reach 1 and 2 mm."""
    if not rows:
        return {}
    mm = np.array([r["mm"] for r in rows])
    return {
        "starts": len(rows),
        "median mm": round(float(np.median(mm)), 2),
        "reach 1 mm": round(float(np.mean(mm >= 1)), 3),
        "reach 2 mm": round(float(np.mean(mm >= 2)), 3),
        "both ways 2 mm": round(float(np.mean(mm.min(1) >= 2)), 3),
    }


def report(rows, draws=4000):
    sure = [r for r in rows if r["agreement"] >= 0.9]
    rest = [r for r in rows if r["agreement"] < 0.9]
    out = {"all": summary(rows), "agree": summary(sure), "do not": summary(rest)}
    rng, names = np.random.default_rng(1), sorted({r["fibre"] for r in rows})
    groups = {n: [r for r in rows if r["fibre"] == n] for n in names}
    gains = []
    for _ in range(draws):  # whole fibres
        drawn = [r for n in rng.choice(names, len(names)) for r in groups[n]]
        ends = [
            [m >= 2 for r in drawn for m in r["mm"] if (r["agreement"] >= 0.9) == k]
            for k in (True, False)
        ]
        if all(ends):
            gains.append(np.mean(ends[0]) - np.mean(ends[1]))
    if gains:
        interval = np.percentile(gains, [2.5, 97.5]).round(3).tolist()
        out["95% interval of the difference in 2 mm"] = interval
    return out


def main():
    root, fibres, starts, out = sys.argv[1:5]
    part, parts = map(int, sys.argv[5:7]) if len(sys.argv) > 5 else (0, 1)
    size = float(re.search(r"([\d.]+)um", root)[1])
    level = max(0, round(np.log2(9.6 / size)))
    factor, micron = 2**level, size * 2**level
    volume, rows = follow.Volume(root, level), []
    with open(starts, newline="") as f:
        table = list(csv.DictReader(f))[part::parts]
    for r in table:
        points = path(Path(fibres) / r["fibre"], factor)
        at = round(float(r["along"]) / factor)
        start = points[at]
        outward = (start - np.array(volume.shape) / 2) * (0, 1, 1)
        axes = follow.layers(volume, start, outward)
        height, agree = follow.vote(follow.cut(volume, start, axes))
        up, side, across = axes
        cells = follow.CELLS
        place = start + cells[:, None, None] * up + cells[None, :, None] * side
        place = place + height[..., None] * across
        valid = np.abs(height) < follow.DEEP - 2
        row = r | {"mm": walks(points, at, place, valid, micron)}
        rows.append(row | {"agreement": round(agree(1000 / micron), 3)})
        print(rows[-1], flush=True)
        done = {"summary": report(rows), "starts": rows}
        Path(out).write_text(json.dumps(done, indent=1))


if __name__ == "__main__":
    main()
