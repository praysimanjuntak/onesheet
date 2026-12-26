# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.2", "scipy>=1.15", "tifffile>=2025.1", "imagecodecs>=2025.3"]
# ///
"""Find the patches that jump, and tell Villa's spiral fitter how many windings lie between the others.

Matt Watts' lattice-unroll gives every surface track a whole winding number. Each patch takes the number most of its
vertices find on the nearest track. A patch whose vertices disagree probably lies on two sheets and is left out.
Rays then go outward at random angles and heights, and the patches a ray meets become one relative-winding collection.
"""

import argparse
import csv
import json
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile
from scipy.spatial import cKDTree

LATTICE = "git+https://github.com/mrwatts88/lattice-unroll@43945167dbd502e277c56dca75ba97e78144ce6a"
# As in its README, except that no track is held back for a test.
VOTES = ["--w-cross", "8", "--w-near", "4", "--split-rounds", "2"]
SURFACES = ["--tail-rel", "0.0005", "--row-step", "20", "--col-step", "20"]
ALL_TRACKS = ["--hold-mod", "0"]
TURN = 2 * np.pi
NONE = -30000  # lattice-unroll's mark for a track point without a number


def lattice(tool, store, *args, **how):
    # Python 3.13 is the newest for which its solver, PyMaxflow, comes ready built.
    uv = ["uv", "tool", "run", "--python", "3.13", "--from", LATTICE]
    command = [*uv, tool, store, *map(str, args)]
    return subprocess.run(command, check=True, text=True, **how).stdout


def direction(store, axis, band, trial):
    """1 or -1, the way the scroll winds. The wrong way breaks more of lattice-unroll's votes, unless no tracks go round."""
    fits = {}
    for sense in (1, -1):
        run = [axis, *band, trial, "--sense", sense, *VOTES, "--split-rounds", 0]
        run += ["--no-surfaces", *ALL_TRACKS]
        log = lattice("lattice-unroll", store, *run, stdout=subprocess.PIPE)
        fits[sense] = float(re.findall(r"vote weight kept ([\d.]+)", log)[-1])
        shutil.rmtree(trial)
    best = max(fits, key=fits.get)
    print(
        f"Winding direction {best}: {fits[best]:.2%} of the votes fit, the other way {fits[-best]:.2%}",
        flush=True,
    )
    return best


def count(folder, axis, sense):
    """Number the tracks of a grow_patches.py folder with lattice-unroll, which can look for the axis as well."""
    store, trial = folder / "tracks.dbm.vctracks", folder / "trial"
    low, high = json.loads((store / "metadata.json").read_text())["z"]
    # Some scrolls have no tracks above or below a certain height, and lattice-unroll needs some in every band.
    z = np.fromfile(store / "z_bounds.i32", "<i4")
    low, high = max(low, int(z.min())), min(high, int(z.max()) + 10)
    middle = (low + high) // 2
    if axis.exists():
        band = [max(low, middle - 100), min(high, middle + 100)]
        sense = sense or direction(store, axis, band, trial)
    else:
        search = [middle, min(middle + 400, high)]
        found = lattice("lattice-centre", store, *search, stdout=subprocess.PIPE)
        x, y, z = map(float, found.split()[-3:])
        part = folder / "axis.part.json"
        part.write_text(json.dumps({"control_points": [{"x": x, "y": y, "z": int(z)}]}))
        band = [max(low, int(z) - 100), min(high, int(z) + 100)]
        sense = sense or direction(store, part, band, trial)
        march = [part, low, high, folder / "march", "--sense", sense, *VOTES]
        lattice("lattice-march", store, *march)
        part.rename(axis)
        shutil.rmtree(folder / "march")
    out = [axis, low, high, folder / "windings", "--sense", sense]
    lattice("lattice-unroll", store, *out, *VOTES, *SURFACES, *ALL_TRACKS)


class Axis:
    def __init__(self, umbilicus):
        points = json.loads(umbilicus.read_text())["control_points"]
        points.sort(key=lambda p: p["z"])
        self.z, self.y, self.x = (
            np.array([p[c] for p in points], float) for c in "zyx"
        )

    def polar(self, zyx):
        """Angle and distance of points from the scroll's axis."""
        y = zyx[:, 1] - np.interp(zyx[:, 0], self.z, self.y)
        x = zyx[:, 2] - np.interp(zyx[:, 0], self.z, self.x)
        return np.arctan2(y, x), np.hypot(y, x)


def near(angle, middle):
    """The same angle on the branch around `middle`."""
    return middle + (angle - middle + np.pi) % TURN - np.pi


def tracks(folder):
    """A third of the numbered track points of a finished lattice-unroll run."""
    (band,) = folder.glob("band_*.npz")
    with np.load(folder / "wind.npz") as solved, np.load(band) as points:
        number, sense = solved["wind"].astype(np.int32), int(solved["sense"])
        kept = np.flatnonzero(number > NONE)[::3]
        return points["zyx"][kept].astype("f4"), number[kept], sense


def vertices(patch, low, high):
    grid = np.stack([tifffile.imread(patch / f"{c}.tif") for c in "zyx"], -1)
    return grid[(grid[..., 0] >= low) & (grid[..., 0] < high)].astype("f4")


def number_patches(points, owner, angle, count, tree, number, sense):
    """Per patch: the winding index at its middle angle, the share of vertices that agree, and that middle angle."""
    middle = np.arctan2(
        np.bincount(owner, np.sin(angle), count),
        np.bincount(owner, np.cos(angle), count),
    )
    found, nearest = tree.query(points, distance_upper_bound=4.0, workers=-1)
    hit = np.isfinite(found)
    # The index steps where the angle jumps from pi to -pi. Inside a small patch that step is taken out.
    step = np.rint((angle[hit] - near(angle[hit], middle[owner[hit]])) / TURN)
    own = number[nearest[hit]] + sense * step.astype(int)
    at, votes = np.unique(np.stack([owner[hit], own]), axis=1, return_counts=True)
    # The most votes first, then the lower number.
    order = np.lexsort((at[1], -votes, at[0]))
    patch, first = np.unique(at[0][order], return_index=True)
    index, share, seen = np.zeros(count, int), np.zeros(count), np.zeros(count, int)
    np.add.at(seen, owner[hit], 1)
    index[patch] = at[1][order][first]
    share[patch] = votes[order][first] / seen[patch]
    return index, share, seen, middle


def rays(points, owner, angle, radius, index, middle, sense, low, high, count):
    """One outward ray after the other: a vertex and its winding index for up to 12 of the patches it meets."""
    rng = np.random.default_rng(1)
    heights = points[:, 0]
    for _ in range(count):
        z, at = rng.uniform(low + 10, high - 10), rng.uniform(-np.pi, np.pi)
        begin, end = np.searchsorted(heights, (z - 10, z + 10))
        aside = (angle[begin:end] - at + np.pi) % TURN - np.pi
        close = np.flatnonzero(np.abs(aside) * radius[begin:end] < 10)
        if len(close) < 2:
            continue
        aside, close = aside[close], close + begin
        off = np.abs(aside) * radius[close] + np.abs(heights[close] - z)
        close = close[np.lexsort((off, owner[close]))]
        close = close[np.r_[True, np.diff(owner[close]) != 0]]
        # `there` is the ray's own branch of the angle, the same for all its patches.
        here, there = near(angle[close], middle[owner[close]]), near(angle[close], at)
        turns = np.rint((here - there) / TURN).astype(int)
        winding = index[owner[close]] + sense * turns
        outward = np.argsort(radius[close])
        close, winding = close[outward], winding[outward]
        _, one = np.unique(winding, return_index=True)
        one = one[rng.permutation(len(one))[:12]]
        if len(one) > 1:
            yield close[one], winding[one]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "folder", type=Path, help="what grow_patches.py wrote: tracks and patches"
    )
    cli.add_argument(
        "--patches",
        type=Path,
        help="a folder of your own tifxyz traces, in the voxels of the tracks",
    )
    cli.add_argument(
        "--axis",
        type=Path,
        help="umbilicus in the voxels of the tracks, else looked for",
    )
    cli.add_argument(
        "--sense",
        type=int,
        choices=(1, -1),
        default=0,
        help="1 if windings go outward clockwise (CW), -1 if not (ACW), else both are tried",
    )
    cli.add_argument(
        "--agree",
        type=float,
        default=0.95,
        help="leave out patches where fewer vertices agree",
    )
    cli.add_argument("--rays", type=int, default=30000)
    a = cli.parse_args()
    axis, patches, out = (
        a.axis or a.folder / "axis.json",
        a.patches or a.folder / "patches",
        a.folder / "linked",
    )
    names = sorted(p.parent.name for p in patches.glob("*/meta.json"))
    if a.axis and not a.axis.exists():
        raise SystemExit(f"No file {a.axis}")
    if not names:
        raise SystemExit(f"No tifxyz patches in {patches}")
    if out.exists():
        raise SystemExit(f"{out} is already there")
    if not (a.folder / "windings/wind.npz").exists():
        count(a.folder, axis, a.sense)
    track_points, number, sense = tracks(a.folder / "windings")
    low, high = int(track_points[:, 0].min()), int(track_points[:, 0].max()) + 1
    with ThreadPoolExecutor(8) as pool:
        parts = list(pool.map(lambda n: vertices(patches / n, low, high), names))
    points = np.concatenate(parts)
    owner = np.repeat(np.arange(len(names)), [len(p) for p in parts])
    angle, radius = Axis(axis).polar(points)
    index, share, seen, middle = number_patches(
        points, owner, angle, len(names), cKDTree(track_points), number, sense
    )
    out.mkdir()
    clear = (seen >= 30) & (share >= a.agree)
    with open(out / "patches.csv", "w", newline="") as f:
        table = csv.writer(f, lineterminator="\n")
        table.writerow(["patch", "agree", "winding", "used", "seen", "vertices"])
        used, size = clear.astype(int), [len(p) for p in parts]
        table.writerows(zip(names, share.round(4), index, used, seen, size))
    for name in np.array(names)[clear]:
        shutil.copytree(patches / name, out / "patches" / name)
    print(f"{clear.sum()} of {len(names)} patches lie on one winding", flush=True)

    # By height, so that a ray reads one stretch.
    order = np.argsort(points[:, 0], kind="stable")
    order = order[clear[owner[order]]]
    points, owner, angle, radius = (
        points[order],
        owner[order],
        angle[order],
        radius[order],
    )
    now, collections, total = int(time.time() * 1000), {}, 0
    for who, winding in rays(
        points, owner, angle, radius, index, middle, sense, low, high, a.rays
    ):
        collection = {
            str(total + i): {
                "p": points[v][::-1].tolist(),
                "wind_a": float(w),
                "creation_time": now,
            }
            for i, (v, w) in enumerate(zip(who, winding))
        }
        total += len(collection)
        collections[str(len(collections))] = {
            "name": f"lattice_{len(collections):06d}",
            "color": [0.2, 0.6, 1.0],
            "metadata": {"winding_is_absolute": False},
            "points": collection,
        }
    (out / "drawn_control_points.json").write_text(
        json.dumps(
            {"vc_pointcollections_json_version": "1", "collections": collections}
        )
    )
    print(f"{len(collections)} rays with {total} points, all in {out}")


if __name__ == "__main__":
    main()
