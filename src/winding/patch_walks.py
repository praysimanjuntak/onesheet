"""How long do grown patches stay on hand-traced fibres? And places from which follow_sheet.py can start on the same fibres.

patch_walks.py OUT.csv FIBRES MOVE FOLDER [AVOID.csv]

FIBRES holds the team's fibre files, MOVE is the transform.json that takes their full-size x y z into the patches' voxels,
FOLDER is the output of grow_patches.py and link_windings.py. Two patches that pass the check are drawn for every fibre,
and a place where the patch lies within 1 voxel of the fibre and goes on for 1 mm both ways. From there it walks along the
fibre until the patch is more than 4.5 voxels away or ends. AVOID names points (x y z): fibres that come within 1,000
voxels of one of them are left out.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import binary_erosion, zoom
from scipy.spatial import cKDTree

UM, LIMIT, FINE, MM = 9.362, 4.5, 10, 1000 / 9.362


def surface(folder):
    """Points of the patch 2 voxels apart, whether they lie on its rim, and the normals."""
    grid = np.stack([tifffile.imread(folder / f"{c}.tif") for c in "xyz"], -1)
    valid = (grid > 0).all(-1)
    size = [(n - 1) * FINE + 1 for n in valid.shape]
    factor = [a / b for a, b in zip(size, valid.shape)]
    fine = [zoom(grid[..., k].astype(float), factor, order=1) for k in range(3)]
    fine = np.stack(fine, -1)
    inside = zoom(valid.astype(float), factor, order=1) > 0.999
    rim = inside & ~binary_erosion(inside, iterations=2)
    normal = np.cross(np.gradient(fine, axis=0), np.gradient(fine, axis=1))
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True) + 1e-9
    return fine[inside], rim[inside], normal[inside]


def compare(points, patch):
    """For every fibre point the distance to the patch, and whether the patch goes on there."""
    place, rim, normal = patch
    far, at = cKDTree(place).query(points)
    offset = points - place[at]
    beside = np.linalg.norm(
        offset - (offset * normal[at]).sum(1, keepdims=True) * normal[at], axis=1
    )
    return far, ~(rim[at] & (beside > 3))


def walk(far, there, at, way):
    """Voxels until the patch is off the fibre, and if it ended first."""
    part = slice(at, None) if way > 0 else slice(at, None, -1)
    off, end = np.flatnonzero(far[part] > LIMIT), np.flatnonzero(~there[part])
    off, end = (int(v[0]) if len(v) else 10**6 for v in (off, end))
    return min(off, end), end <= off


def main():
    out, fibres, move, folder = Path(sys.argv[1]), *map(Path, sys.argv[2:5])
    matrix = np.array(json.loads(move.read_text())["transformation_matrix"])[:3]
    avoid = np.empty((0, 3))
    if len(sys.argv) > 5:
        with open(sys.argv[5], newline="") as f:
            avoid = [[float(r[c]) for c in "xyz"] for r in csv.DictReader(f)]
    with open(folder / "linked/patches.csv", newline="") as f:
        names = sorted(r["patch"] for r in csv.DictReader(f) if r["used"] == "1")
    points = []
    for n in names:
        grid = [tifffile.imread(folder / "patches" / n / f"{c}.tif") for c in "xyz"]
        grid = np.stack(grid, -1)
        points.append(grid[(grid > 0).all(-1)])
    owner = np.repeat(np.arange(len(names)), [len(p) for p in points])
    points = np.concatenate(points)
    tree, low, high = cKDTree(points), points[:, 2].min(), points[:, 2].max()
    rng, rows, passed = np.random.default_rng(139), [], 0
    for file in sorted(fibres.glob("*.json")):
        about = json.loads(file.read_text())
        full = np.array(about["line_points"], float)
        if len(full) < 5:
            continue
        along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(full, axis=0), axis=1))]
        moved = full @ matrix[:, :3].T + matrix[:, 3]
        if any(np.linalg.norm(moved - p, axis=1).min() <= 1000 for p in avoid):
            continue
        length = np.linalg.norm(np.diff(moved, axis=0), axis=1)
        length = np.r_[0, np.cumsum(length)]
        s = np.arange(0, length[-1], 1.0)
        line = np.stack([np.interp(s, length, moved[:, k]) for k in range(3)], -1)
        slices = (line[:, 2] > low) & (line[:, 2] < high)
        if slices.sum() < 2 * MM:
            continue
        passed += 1
        near = tree.query_ball_point(line[slices][::8], 14)
        close = np.unique(owner[np.unique(np.concatenate([*near, []]).astype(int))])
        found = 0
        for i in rng.permutation(close):
            far, there = compare(line, surface(folder / "patches" / names[i]))
            reach = int(MM) + 1
            on = np.flatnonzero(far <= 1)
            on = [
                a
                for a in on
                if a >= reach
                and a + reach < len(line)
                and there[a - reach : a + reach + 1].all()
            ]
            if not on:
                continue
            at = int(rng.choice(on))
            ways = [walk(far, there, at, way) for way in (1, -1)]
            tag = about["hv_classification"]
            start = np.interp(s[at], length, along)
            place = [round(np.interp(start, along, full[:, k]), 1) for k in range(3)]
            kind = tag.get("manual_tag") or tag.get("automatic_tag")
            mm = [round(v / MM, 3) for v, _ in ways]
            ends = [int(e) for _, e in ways]
            rows.append(
                [file.name, round(float(start), 1), *place, kind, names[i], *mm, *ends]
            )
            found += 1
            if found == 2:
                break
    head = "fibre along x y z kind patch patch_mm_on patch_mm_back ends_on ends_back"
    with open(out, "w", newline="") as f:
        table = csv.writer(f, lineterminator="\n")
        table.writerow(head.split())
        table.writerows(rows)
    print(
        f"{passed} fibres in these slices, {len(rows)} starts on {len({r[0] for r in rows})}"
    )


if __name__ == "__main__":
    main()
