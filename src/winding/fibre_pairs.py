"""Check the winding steps between patches against fibres that people traced by hand.

fibre_pairs.py OUT.json FIBRES MOVE FOLDER

FIBRES holds the team's fibre files (dl.ash2txt.org/other/annotators/0332_fibers and 0139_fibers).
MOVE takes their full-size x y z into the patches' voxels: a factor, or a transform.json of the open data.
FOLDER is the output of grow_patches.py and link_windings.py.

A horizontal fibre runs along one sheet, so one full turn along it is one winding further.
Two patches within 4 voxels of the same fibre are a pair. It is right if their numbers differ by
exactly the turns the fibre makes between them. Vertical fibres are left out: they lie on the other
side of the sheet, nearer to the next one.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import tifffile
from scipy.spatial import cKDTree

TURN, NEAR, EVERY = 2 * np.pi, 4.0, 5.0


def horizontal(f):
    tag = f["hv_classification"]
    return (tag.get("manual_tag") or tag.get("automatic_tag")) == "H" and len(f["line_points"]) > 9


def main():
    out, fibres, move, folder = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
    if move.endswith(".json"):
        matrix = np.array(json.loads(Path(move).read_text())["transformation_matrix"], float)[:3]
    else:
        matrix = np.eye(3, 4) * float(move)
    axis = sorted(json.loads((folder / "axis.json").read_text())["control_points"], key=lambda p: p["z"])
    az, ay, ax = (np.array([p[c] for p in axis], float) for c in "zyx")

    def angle(p):
        return np.arctan2(p[:, 1] - np.interp(p[:, 0], az, ay), p[:, 2] - np.interp(p[:, 0], az, ax))

    rows = {r["patch"]: r for r in csv.DictReader(open(folder / "linked/patches.csv"))}
    names = sorted(rows)
    points = []
    for n in names:
        g = np.stack([tifffile.imread(folder / "patches" / n / f"{c}.tif") for c in "zyx"], -1)
        points.append(g[(g > 0).all(-1)].astype(float))
    owner = np.repeat(np.arange(len(names)), [len(p) for p in points])
    points = np.concatenate(points)
    turn = angle(points)
    middle = np.arctan2(np.bincount(owner, np.sin(turn)), np.bincount(owner, np.cos(turn)))
    number = np.array([int(rows[n]["winding"]) for n in names])
    kept = np.array([rows[n]["used"] == "1" for n in names])
    sense = int(np.load(folder / "windings/wind.npz")["sense"])
    low, high = points[:, 0].min(), points[:, 0].max()
    trees = [np.flatnonzero(kept[owner] == k) for k in (True, False)]
    trees = [(i, cKDTree(points[i])) for i in trees if len(i)]

    # One row per fibre: right pairs and all pairs, for both kept, both kept about one turn apart, one or two left out.
    found = []
    for path in sorted(fibres.glob("*.json")):
        f = json.loads(path.read_text())
        if not horizontal(f):
            continue
        p = np.array(f["line_points"], float) @ matrix[:, :3].T + matrix[:, 3]
        p = p[:, ::-1]
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        s = np.arange(0, length[-1], EVERY)
        p = np.stack([np.interp(s, length, p[:, k]) for k in range(3)], -1)
        along = np.unwrap(angle(p))
        inside = (p[:, 0] >= low) & (p[:, 0] < high)
        if inside.sum() < 10:
            continue
        which, vote, at = [], [], []
        for index, tree in trees:
            d, k = tree.query(p[inside], distance_upper_bound=NEAR)
            hit = np.isfinite(d)
            k = index[k[hit]]
            own, here = owner[k], middle[owner[k]]
            here = here + (turn[k] - here + np.pi) % TURN - np.pi
            which.append(own)
            vote.append(number[own] - sense * np.rint((along[inside][hit] - here) / TURN))
            at.append(along[inside][hit])
        which, vote, at = map(np.concatenate, (which, vote, at))
        patch = np.unique(which)
        if len(patch) < 2:
            continue
        vote = np.array([np.median(vote[which == q]) for q in patch])
        at = np.array([np.median(at[which == q]) for q in patch])
        i, j = np.triu_indices(len(patch), 1)
        right, both = vote[i] == vote[j], kept[patch[i]] & kept[patch[j]]
        apart = np.abs(at[i] - at[j]) / TURN
        one = both & (apart > 0.75) & (apart < 1.25)
        found.append([path.name, *(int(v) for k in (both, one, ~both) for v in ((right & k).sum(), k.sum()))])

    n = np.array([r[1:] for r in found], float)
    pick = np.random.default_rng(1).integers(len(n), size=(4000, len(n)))
    share = lambda k, m: m[..., 2 * k].sum(-1) / np.maximum(1, m[..., 2 * k + 1].sum(-1))
    result = {"window": folder.name, "patches": len(names), "kept": int(kept.sum()), "sense": sense, "fibres": len(n)}
    for k, label in enumerate(("both kept", "both kept, about one turn apart", "one or two left out")):
        has = n[n[:, 2 * k + 1] > 0]
        result[label] = {
            "right": float(share(k, n)),
            "interval": np.percentile(share(k, n[pick]), [2.5, 97.5]).tolist(),
            "pairs": int(n[:, 2 * k + 1].sum()),
            "fibres": len(has),
            "mean of the fibres": float((has[:, 2 * k] / has[:, 2 * k + 1]).mean()) if len(has) else None,
        }
    gap = share(0, n[pick]) - share(2, n[pick])
    result["kept minus left out"] = [float(share(0, n) - share(2, n)), *np.percentile(gap, [2.5, 97.5]).tolist()]
    print(json.dumps(result, indent=1))
    out.write_text(json.dumps(result | {"rows": found}) + "\n")


if __name__ == "__main__":
    main()
