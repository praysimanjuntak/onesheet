"""The count from tracks alone against the team's best fit, on lines people traced by hand in PHerc0332.

count_lines.py votes WINDOWS LINES RECORDS OUT      the counted number along every line, from link_windings.py folders
count_lines.py score OUT SCORES RESULT.json         the same points in the published FR20 fits, and the held-back patches

A line follows one sheet, so its winding number minus the turns made along it stays the same. A point is right if it
is less than half a winding from the median of its line. The rule is the team's own (eval/slice_eval.py, f05).
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

TURN, NEAR = 2 * np.pi, 4.0
CENTRE = 1000  # the windows are 2,000 slices high and named after their first slice


def lines(folder):
    """Every eighth point of the 51 slice lines, as the team scores them, in the voxels of the tracks (z y x)."""
    for f in sorted(folder.glob("*.json")):
        points = [
            p["position"] if isinstance(p, dict) else p
            for p in json.loads(f.read_text())["line_points"]
        ]
        yield f.stem.rsplit("_", 1)[-1], np.array(points, float)[::8, ::-1] / 4


def held(records):
    """The 22 fibres the team holds back from its fits."""
    fibres = {}
    for r in json.loads(records.read_text()):
        fibres.setdefault(r["source_fiber"], []).append((r["src_index"], *r["p"][::-1]))
    for name, rows in sorted(fibres.items()):
        yield name, np.array(sorted(rows))[:, 1:]


def votes(windows, folder, records, out):
    from scipy.spatial import cKDTree

    from link_windings import Axis, tracks

    paths = [("line", *p) for p in lines(Path(folder))]
    paths += [("fibre", *p) for p in held(Path(records))]
    starts = sorted(int(d.name[1:]) for d in Path(windows).glob("z*") if d.is_dir())
    which = np.concatenate([np.full(len(p), i) for i, (*_, p) in enumerate(paths)])
    points = np.concatenate([p for *_, p in paths])
    middle = np.array(starts) + CENTRE
    window = np.abs(points[:, :1] - middle).argmin(1)
    vote = np.full(len(points), np.nan)
    for w, start in enumerate(starts):
        here = Path(windows) / f"z{start}"
        numbered, number, sense = tracks(here / "windings")
        axis = Axis(here / "axis.json")
        found, nearest = cKDTree(numbered).query(points, distance_upper_bound=NEAR)
        for i in np.unique(which[window == w]):
            part = np.flatnonzero((which == i) & (window == w))
            along = np.unwrap(axis.polar(points[part])[0])
            hit = np.isfinite(found[part])
            track = nearest[part][hit]
            turns = np.rint((along[hit] - axis.polar(numbered[track])[0]) / TURN)
            vote[part[hit]] = number[track] - sense * turns
        print(start, "sense", sense, len(numbered), "track points", flush=True)
    kinds, names = np.array([p[0] for p in paths]), np.array([p[1] for p in paths])
    out = Path(out)
    out.mkdir(exist_ok=True)
    np.savez(
        out / "lines.npz",
        kinds=kinds,
        names=names,
        which=which,
        points=points,
        window=window,
        vote=vote,
    )

    # Every patch by the window that holds most of it.
    best = {}
    for start in starts:
        with open(Path(windows) / f"z{start}/linked/patches.csv", newline="") as f:
            for row in csv.DictReader(f):
                row["window"] = start
                if row["patch"] not in best or int(row["vertices"]) > int(
                    best[row["patch"]]["vertices"]
                ):
                    best[row["patch"]] = row
    with open(out / "patches.csv", "w", newline="") as f:
        table = csv.DictWriter(f, list(next(iter(best.values()))), lineterminator="\n")
        table.writeheader()
        table.writerows(best[n] for n in sorted(best))


def share(rows, a, b):
    """Points right over points, for the count and for the fit, and their difference with whole blocks redrawn."""
    n = np.array(rows, float)
    pick = np.random.default_rng(1).integers(len(n), size=(4000, len(n)))
    value = lambda m: m[..., a].sum(-1) / m[..., b].sum(-1)
    return [float(value(n)), *np.percentile(value(n[pick]), [2.5, 97.5]).tolist()]


def score(found, scores, out):
    from grow_judge import Published

    d = np.load(Path(found) / "lines.npz")
    points, which, window, vote = d["points"], d["which"], d["window"], d["vote"]
    fits = []
    for seed in (1, 2):
        number, angle = Published(seed, 690, 8395).winding(points)
        flat = np.empty(len(points))
        for i in np.unique(which):
            part = which == i
            flat[part] = number[part] - (np.unwrap(angle[part]) - angle[part]) / TURN
        fits.append(flat)
    rows, result = [], {}
    for i in np.unique(which):
        for w in np.unique(window[which == i]):
            part = np.flatnonzero((which == i) & (window == w))
            seen = part[np.isfinite(vote[part])]
            if len(seen) < 10:
                continue
            right = lambda value, k: int(
                (np.abs(value[k] - np.median(value[k])) < 0.5).sum()
            )
            rows.append(
                {
                    "kind": str(d["kinds"][i]),
                    "name": str(d["names"][i]),
                    "z": float(points[part, 0].mean()),
                    "points": len(part),
                    "seen": len(seen),
                    "count": right(vote, seen),
                    "fit": [right(f, seen) for f in fits],
                    "fit, all points": [right(f, part) for f in fits],
                    "turns": float(np.ptp(np.unwrap(angle[part])) / TURN),
                }
            )
    for kind, keep in (
        ("51 hand-traced lines", lambda r: r["kind"] == "line"),
        (
            "held-back fibres that go round",
            lambda r: r["kind"] == "fibre" and r["turns"] >= 0.5,
        ),
        (
            "held-back fibres that run upwards",
            lambda r: r["kind"] == "fibre" and r["turns"] < 0.5,
        ),
    ):
        mine = sorted((r for r in rows if keep(r)), key=lambda r: r["z"])
        size = (
            5 if kind.startswith("51") else 1
        )  # neighbouring lines are 40 to 80 slices apart, so five make a block
        blocks = [
            [
                sum(r["count"] for r in b),
                sum(sum(r["fit"]) / 2 for r in b),
                sum(r["seen"] for r in b),
                sum(sum(r["fit, all points"]) / 2 for r in b),
                sum(r["points"] for r in b),
            ]
            for b in (mine[i : i + size] for i in range(0, len(mine), size))
        ]
        gap = [[b[0] - b[1], b[2]] for b in blocks]
        result[kind] = {
            "parts": len(mine),
            "points": sum(b[4] for b in blocks),
            "with a track nearby": sum(b[2] for b in blocks),
            "count right": share(blocks, 0, 2),
            "FR20 right, same points": share(blocks, 1, 2),
            "FR20 right, all points": share(blocks, 3, 4),
            "count minus FR20": share(gap, 0, 1),
            "mean of the parts": [
                float(np.mean([r["count"] / r["seen"] for r in mine])),
                float(np.mean([sum(r["fit"]) / 2 / r["seen"] for r in mine])),
            ],
        }
    result["held-back patches"] = patches(Path(found), Path(scores))
    print(json.dumps(result, indent=1))
    Path(out).write_text(json.dumps(result | {"rows": rows}) + "\n")


def patches(found, folder):
    """How much of the team's held-back patches its fits satisfy, for those that pass our check and the others.

    FOLDER holds the published scores (results/s*/scores_trim.json) of the fits as FR20_s1.json and so on.
    """
    with open(found / "patches.csv", newline="") as f:
        table = {r["patch"]: r for r in csv.DictReader(f)}
    result = {}
    for fit in ("FR20", "WC21"):
        runs = [
            json.loads((folder / f"{fit}_s{s}.json").read_text())["held_patches"][
                "patches"
            ]
            for s in (1, 2)
        ]
        names = sorted(runs[0])
        area = np.array([runs[0][n]["frozen_area"] for n in names])
        good = np.mean([[r[n]["satisfied_area"] for n in names] for r in runs], 0)
        seen = np.array([int(table[n]["seen"]) >= 30 for n in names])
        used = np.array([table[n]["used"] == "1" for n in names])
        rows = np.stack(
            [good * used, area * used, good * (seen & ~used), area * (seen & ~used)], 1
        )
        n = np.random.default_rng(1).integers(len(rows), size=(4000, len(rows)))
        gap = lambda m: (
            m[..., 0].sum(-1) / m[..., 1].sum(-1)
            - m[..., 2].sum(-1) / m[..., 3].sum(-1)
        )
        result[fit] = {
            "patches": len(names),
            "all": float(good.sum() / area.sum()),
            "pass": [int(used.sum()), *share(rows[used], 0, 1)],
            "flagged": [int((seen & ~used).sum()), *share(rows[seen & ~used], 2, 3)],
            "too few tracks": int((~seen).sum()),
            "pass minus flagged": [
                float(gap(rows)),
                *np.percentile(gap(rows[n]), [2.5, 97.5]).tolist(),
            ],
        }
    return result


if __name__ == "__main__":
    {"votes": votes, "score": score}[sys.argv[1]](*sys.argv[2:])
