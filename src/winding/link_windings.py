# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.2", "scipy>=1.15", "tifffile>=2025.1", "imagecodecs>=2025.3"]
# ///
"""Find the patches that jump, and tell Villa's spiral fitter how many windings lie between the others.

Matt Watts' lattice-unroll gives every surface track a whole winding number. Each patch takes the number most of its
vertices find on the nearest track. A patch whose vertices disagree probably lies on two sheets and is left out.
Rays then go outward at random angles and heights, and the patches a ray meets become one relative-winding collection.
With --cut such a patch is not lost: it is cut where the winding changes, and the pieces that lie on one winding stay.
With --windings the numbers come from finished windings instead, such as sheetwalk's, and nothing has to be counted.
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
from scipy.ndimage import label, uniform_filter
from scipy.spatial import cKDTree

LATTICE = "git+https://github.com/mrwatts88/lattice-unroll@43945167dbd502e277c56dca75ba97e78144ce6a"
# As in its README, except that no track is held back for a test.
VOTES = ["--w-cross", "8", "--w-near", "4", "--split-rounds", "2"]
SURFACES = ["--tail-rel", "0.0005", "--row-step", "20", "--col-step", "20"]
ALL_TRACKS = ["--hold-mod", "0"]
TURN = 2 * np.pi
NONE = -30000  # lattice-unroll's mark for a track point without a number
# Where the middle was found, the innermost whole turn has a radius up to 215 voxels. Where it was missed, up to 1,637.
WIDE = 300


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
    if fits[best] - fits[-best] < 0.001:
        print(
            "That is a tie, so the direction is a guess. Look at a slice: if the sheets go outward clockwise,"
            " it is --sense 1, else --sense -1",
            flush=True,
        )
    return best


def runs_through(umbilicus, zyx, low, high):
    """Stop if the middle line does not run through these points."""
    line, z = Axis(umbilicus), (low + high) / 2
    if not line.z[0] <= z <= line.z[-1]:
        raise SystemExit(
            f"{umbilicus} covers z {line.z[0]:.0f} to {line.z[-1]:.0f}, but z {low} to {high} is to be linked"
        )
    y, x = (np.interp(z, line.z, v) for v in (line.y, line.x))
    (y0, x0), (y1, x1) = zyx[:, 1:].min(0), zyx[:, 1:].max(0)
    if not (y0 <= y <= y1 and x0 <= x <= x1):
        raise SystemExit(
            f"{umbilicus} runs at x {x:.0f}, y {y:.0f}, but the sheets lie at x {x0:.0f} to {x1:.0f},"
            f" y {y0:.0f} to {y1:.0f}. Is it in their voxels?"
        )


def missed(axis):
    """What to say if lattice-march did not find the middle of the scroll everywhere."""
    points = json.loads(axis.read_text())["control_points"]
    wide = sorted(int(p["z"]) for p in points if p.get("radius", 0) > WIDE)
    if len(points) == 1:
        where = f"at one height only, z {points[0]['z']}"
    elif wide:
        where = f"nowhere near z {', '.join(map(str, wide))}"
    else:
        return ""
    return f"The middle of the scroll was found {where}. Away from it the winding numbers can be wrong. Give a line with --axis"


def count(folder, axis, sense):
    """Number the tracks of a grow_patches.py folder with lattice-unroll, which can look for the axis as well."""
    store, trial = folder / "tracks.dbm.vctracks", folder / "trial"
    low, high = json.loads((store / "metadata.json").read_text())["z"]
    # Some scrolls have no tracks above or below a certain height, and lattice-unroll needs some in every band.
    z = np.fromfile(store / "z_bounds.i32", "<i4")
    low, high = max(low, int(z.min())), min(high, int(z.max()) + 10)
    middle = (low + high) // 2
    if axis.exists():
        points = np.memmap(store / "coordinates.i32", "<i4", "r").reshape(-1, 3)
        some = np.asarray(points[:: 1 + len(points) // 100000])
        runs_through(axis, some, low, high)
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


def finished(folder, axis, low, high):
    """The points of finished windings, one tifxyz folder each, w001 innermost, numbered like the tracks of lattice-unroll."""
    points, numbers, along = [], [], []
    for sheet in sorted(p for p in folder.glob("w[0-9]*") if (p / "z.tif").exists()):
        z = tifffile.imread(sheet / "z.tif")
        rows = np.flatnonzero(((z >= low) & (z < high)).any(1))
        if not len(rows):
            continue
        rest = (tifffile.imread(sheet / f"{c}.tif")[rows] for c in "yx")
        grid = np.stack([z[rows], *rest], -1).astype("f4")
        grid[grid[..., 2] <= 0] = np.nan
        for side in range(2):  # their points lie about 18 voxels apart, now 6
            here, there = grid[:-1], grid[1:]
            grid = np.stack([here + (there - here) * i / 3 for i in range(3)], 1)
            grid = grid.reshape(-1, *here.shape[1:]).swapaxes(0, 1)
        inside = (grid[..., 0] >= low) & (grid[..., 0] < high)
        points.append(grid[inside])
        along.append(np.nonzero(inside)[1] / grid.shape[1])
        numbers.append(np.full(len(along[-1]), int(sheet.name[1:]), np.int32))
    if not sum(map(len, points)):
        raise SystemExit(f"No windings between z {low} and {high} in {folder}")
    points, numbers, along = map(np.concatenate, (points, numbers, along))
    angle, _ = axis.polar(points)
    # A sheet is one turn from a half plane outward, so the column says how far round a point lies, behind any hole.
    # Only in the direction the scroll winds does every point give the same half plane.
    starts = {s: np.exp(1j * (angle - s * TURN * along)).mean() for s in (1, -1)}
    sense = max(starts, key=lambda s: abs(starts[s]))
    # 1 if they all agree. 0.73 or more in eleven scrolls of sheetwalk's, at most 0.23 in the wrong direction.
    if abs(starts[sense]) < 0.5:
        raise SystemExit(
            f"The windings in {folder} are not whole turns, each from the same half plane, or --axis is not their middle"
        )
    laps = (np.angle(starts[sense]) + sense * TURN * along - angle) / TURN
    # The index steps where the angle jumps from pi to -pi, as in the tracks.
    return points, numbers + sense * np.rint(laps).astype(np.int32), sense


def read(patch, order):
    """The vertices of a tifxyz, -1 where it has none or its mask.tif leaves them out."""
    grid = np.stack([tifffile.imread(patch / f"{c}.tif") for c in order], -1)
    if (patch / "mask.tif").exists():
        mask = tifffile.imread(patch / "mask.tif", key=0)
        mask = mask[..., 0] if mask.ndim == 3 else mask
        every = [m // g for m, g in zip(mask.shape, grid.shape)]
        if [e * g for e, g in zip(every, grid.shape)] != list(mask.shape):
            raise SystemExit(f"{patch}/mask.tif does not fit its vertices")
        grid[mask[:: every[0], :: every[1]] == 0] = -1
    return grid


def vertices(patch, low, high):
    grid = read(patch, "zyx")
    return grid[(grid[..., 0] >= low) & (grid[..., 0] < high)].astype("f4")


def number_patches(points, owner, angle, count, tree, number, sense):
    """Per patch: the winding index at its middle angle, the share of vertices that agree, and that middle angle.
    Last the index of every single vertex, NONE where no numbered point is near."""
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
    single = np.full(len(points), NONE)
    single[hit] = own
    return index, share, seen, middle, single


def cut(patch, out, low, high, single):
    """Write the parts of a patch that lie on one winding each. Around a change of the winding 40 voxels are left out."""
    grid = read(patch, "xyz")
    inside = (grid[..., 2] >= low) & (grid[..., 2] < high)
    index = np.full(inside.shape, NONE)
    index[inside] = single
    meta = json.loads((patch / "meta.json").read_text())
    window = [2 * round(40 * s) + 1 for s in meta["scale"][::-1]]
    near_by = lambda mask: uniform_filter(mask.astype("f4"), window, mode="constant")
    seen, names = near_by(index > NONE), []
    numbers, votes = np.unique(index[index > NONE], return_counts=True)
    for number in numbers[votes >= 30]:
        same = near_by(index == number)
        parts, _ = label(inside & (same > 0) & (same >= 0.95 * seen))
        size = np.bincount(parts.ravel())
        for part in 1 + np.flatnonzero(size[1:] >= 60):
            keep = parts == part
            rows, columns = np.flatnonzero(keep.any(1)), np.flatnonzero(keep.any(0))
            box = np.s_[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]
            piece = out / f"{patch.name}_cut{len(names)}"
            piece.mkdir(parents=True)
            for i, c in enumerate("xyz"):
                kept = np.where(keep, grid[..., i], -1)[box]
                tifffile.imwrite(piece / f"{c}.tif", kept.astype("f4"))
            corners = [grid[keep].min(0).tolist(), grid[keep].max(0).tolist()]
            whole = (grid[..., 2] > 0).sum()
            areas = {
                k: v * size[part] / whole
                for k, v in meta.items()
                if k.startswith("area")
            }
            text = json.dumps(meta | areas | {"uuid": piece.name, "bbox": corners})
            (piece / "meta.json").write_text(text)
            names.append(piece.name)
    return names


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
    cli.add_argument(
        "--cut",
        action="store_true",
        help="cut such patches where the winding changes instead of leaving them out",
    )
    cli.add_argument("--rays", type=int, default=30000)
    cli.add_argument(
        "--windings",
        type=Path,
        help="a folder of finished windings (w001, w002, ... outward, tifxyz) in the voxels of the patches, instead of a count; needs --axis",
    )
    cli.add_argument(
        "--z", type=int, nargs=2, help="with --windings: the slices to link"
    )
    a = cli.parse_args()
    axis, patches, out = (
        a.axis or a.folder / "axis.json",
        a.patches or a.folder / "patches",
        a.folder / "linked",
    )
    names = sorted(p.parent.name for p in patches.glob("*/meta.json"))
    if a.windings and not (a.axis and a.z):
        raise SystemExit("--windings needs --axis and --z")
    if a.axis and not a.axis.exists():
        raise SystemExit(f"No file {a.axis}")
    if not names:
        raise SystemExit(f"No tifxyz patches in {patches}")
    if out.exists():
        raise SystemExit(f"{out} is already there")
    if a.windings:
        track_points, number, sense = finished(a.windings, Axis(axis), *a.z)
        runs_through(axis, track_points, *a.z)
    else:
        done = a.folder / "windings"
        used = done / "axis.json"
        if not (done / "wind.npz").exists():
            count(a.folder, axis, a.sense)
            shutil.copy(axis, used)
        track_points, number, sense = tracks(done)
        # Versions before 0.22.1 kept no copy of a line that was given.
        kept = used if used.exists() else a.folder / "axis.json"
        other = a.axis and a.axis.read_bytes() != (
            used.read_bytes() if used.exists() else b""
        )
        if other or not kept.exists() or a.sense not in (0, sense):
            raise SystemExit(
                f"{done} was counted about another middle line or in the other direction. Delete it to count again"
            )
        axis = kept
    low, high = int(track_points[:, 0].min()), int(track_points[:, 0].max()) + 1
    tree = cKDTree(track_points)

    def look(folders):
        with ThreadPoolExecutor(8) as pool:
            parts = list(pool.map(lambda p: vertices(p, low, high), folders))
        points = np.concatenate(parts)
        owner = np.repeat(np.arange(len(parts)), [len(p) for p in parts])
        angle, radius = Axis(axis).polar(points)
        found = number_patches(points, owner, angle, len(parts), tree, number, sense)
        return points, owner, angle, radius, *found

    folders = [patches / n for n in names]
    points, owner, angle, radius, index, share, seen, middle, single = look(folders)
    if not seen.any():
        raise SystemExit(
            f"No patch in {patches} has a numbered track near it. The numbers reach from z {low} to {high}."
            " Do the patches lie there, and in the same voxels?"
        )
    out.mkdir()
    if a.cut:
        begin = np.searchsorted(owner, np.arange(len(names) + 1))
        jumps = np.flatnonzero((seen >= 30) & (share < a.agree))
        for i in jumps:
            own = single[begin[i] : begin[i + 1]]
            made = cut(folders[i], out / "cut", low, high, own)
            folders += [out / "cut" / n for n in made]
        print(
            f"{len(jumps)} patches cut into {len(folders) - len(names)} pieces",
            flush=True,
        )
        names = [f.name for f in folders]
        points, owner, angle, radius, index, share, seen, middle, single = look(folders)
    clear = (seen >= 30) & (share >= a.agree)
    with open(out / "patches.csv", "w", newline="") as f:
        table = csv.writer(f, lineterminator="\n")
        table.writerow(["patch", "agree", "winding", "used", "seen", "vertices"])
        size = np.bincount(owner, minlength=len(names))
        table.writerows(
            zip(names, share.round(4), index, clear.astype(int), seen, size)
        )
    for i in np.flatnonzero(clear):
        shutil.copytree(folders[i], out / "patches" / names[i])
    shutil.rmtree(out / "cut", ignore_errors=True)
    print(f"{clear.sum()} of {len(names)} patches lie on one winding", flush=True)
    if not clear.any():
        raise SystemExit(f"Nothing to fit. {out / 'patches.csv'} says why")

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
    if not collections:
        print("No ray meets two of these patches, so the fitter gets no winding steps")
    found = a.folder / "axis.json"
    if found.exists() and found.read_bytes() == axis.read_bytes() and missed(axis):
        print(missed(axis))


if __name__ == "__main__":
    main()
