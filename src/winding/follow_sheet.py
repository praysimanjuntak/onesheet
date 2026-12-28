# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "scipy", "tifffile", "numcodecs", "vc-delta3d>=0.3.2"]
# ///
"""Follow one papyrus sheet from a point, also where it touches the next one.

follow_sheet.py VOLUME OUT X Y Z [X Y Z ...]
follow_sheet.py VOLUME OUT --places PLACES.csv [--only PLACE ...]

VOLUME is an OME-Zarr of the open data, a web address or a folder. X Y Z are its full-size voxels, as VC3D shows them.
For every point OUT gets a surface of 4.4 mm across (tifxyz) that goes through the point.

It reads only the CT, about 150 MB for each point, and needs no graphics card. Starting at the point it flattens the CT
along the surface found so far, reads what slope of the papyrus layers is left and how far neighbouring depth profiles
are shifted against each other, corrects the surface and widens the circle.

Six runs with different settings vote. The tool prints how well they agree, a hint how far to trust the surface.

--places: two unrollings part, which of them stays on the sheet? The table has the columns place, mark, z, y, x, like the
lists of Abd Elilah's spiral-fit-repair. The mark P is a point on which both agree, the others say where each goes on.
The surface from P goes with the nearest mark if that is closer than 42 um, and with none otherwise. The answers are in
OUT/answers.csv. A mark more than 2.2 mm away is out of reach.
"""

import argparse
import csv
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile
from numcodecs import get_codec
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates, zoom
from scipy.sparse import csr_matrix, diags, kron, vstack
from scipy.sparse.linalg import LinearOperator, cg, splu, spsolve
from scipy.spatial import cKDTree

# All lengths are voxels of the level that is read, about 9.6 um wide. The grid has a point every other voxel.
STEP, REACH, DEEP, SLAB = 2, 230, 80, 16
RADII = 14, 22, 32, 46, 66, 94, 134, 180, 230
SHIFTS = np.arange(-4, 5)
CELLS = np.arange(-REACH, REACH + 1, STEP, dtype=float)
MIDDLE = len(CELLS) // 2
FAR = np.hypot(CELLS[:, None], CELLS[None])
AGREE = 3  # voxels
MARK = 42.13  # um, 4.5 voxels of 9.36 um

# outward: follow a depth that much further out. gap: that much towards the side where the nearest gap is.
# window: half height and width of the profiles compared. same: weight of the profile around the start.
RUNS = (
    {},
    {"outward": 2},
    {"gap": 2},
    {"window": (11, 6.0)},
    {"same": 0.03},
    {"same": 0.03, "outward": 2},
)


class Volume:
    """One level of an OME-Zarr, read block by block: plain Zarr 2, or a packed copy of the open data (.vcd3d.zarr)."""

    def __init__(self, root, level):
        self.root, self.tables = f"{root.rstrip('/')}/{level}", {}
        if about := self.get(".zarray"):
            about = json.loads(about)
            self.shape, self.chunk = about["shape"], np.array(about["chunks"])
            self.type, self.codec = np.dtype(about["dtype"]), about["compressor"]
            self.between, self.files = about.get("dimension_separator", "."), None
            return
        # Zarr 3: small blocks in large files, and at the end of each file a table that says where they lie.
        about = json.loads(self.get("zarr.json") or "{}")
        try:
            inner = about["codecs"][0]["configuration"]
            names = [c["name"] for c in inner["codecs"] + inner["index_codecs"]]
            files = np.array(about["chunk_grid"]["configuration"]["chunk_shape"])
            known = inner["index_location"] == "end"
        except (KeyError, IndexError, TypeError):
            names, known = [], False
        if not known or names != ["bytes", "vc-delta3d", "bytes", "crc32c"]:
            raise SystemExit(f"No scan that can be read here at {self.root}")
        self.shape, self.chunk = about["shape"], np.array(inner["chunk_shape"])
        self.type, self.files = np.dtype(about["data_type"]), files // self.chunk

    def get(self, name, span=None):
        """A file, or the bytes of it from one place to another, -n: the last n. None if it does not exist."""
        if "://" not in self.root:
            file = Path(self.root, name)
            if not file.exists():
                return None
            with open(file, "rb") as f:
                if span:
                    f.seek(*((span[0], 0) if span[1] else (span[0], 2)))
                return f.read(span[1] - span[0] if span and span[1] else -1)
        ask = urllib.request.Request(f"{self.root}/{name}")
        if span:
            first, end = span
            ask.add_header(
                "Range", f"bytes={first}-{end - 1}" if end else f"bytes={first}"
            )
        for wait in (1, 3, 9, 20, None):
            try:
                with urllib.request.urlopen(ask, timeout=60) as f:
                    return f.read()
            except OSError as e:
                if getattr(e, "code", 0) == 404:  # an empty block
                    return None
                if wait is None:
                    raise
                time.sleep(wait)

    def packed(self, key):
        """A block out of the file it is packed in, None if it is empty."""
        import vc_delta3d

        file, inside = tuple(key // self.files), tuple(key % self.files)
        name = "c/" + "/".join(map(str, file))
        if file not in self.tables:
            size = 16 * int(np.prod(self.files))
            table = self.get(name, (-(size + 4), 0))  # behind it a checksum
            self.tables[file] = table and np.frombuffer(table[:size], "<u8").tolist()
        if not self.tables[file]:
            return None
        at = 2 * int(np.ravel_multi_index(inside, self.files))
        first, size = self.tables[file][at : at + 2]
        if first == 2**64 - 1:
            return None
        whole = int(np.prod(self.chunk)) * self.type.itemsize
        return vc_delta3d.decompress(self.get(name, (first, first + size)), whole)

    def block(self, key):
        if self.files is not None:
            data = self.packed(key)
        else:
            data = self.get(self.between.join(map(str, key)))
            if data is not None and self.codec:
                data = get_codec(self.codec).decode(data)
        if data is None:
            return np.zeros(self.chunk, self.type)
        return np.frombuffer(data, self.type).reshape(self.chunk)

    def box(self, low, high, needed=lambda middle, reach: True):
        out, size = np.zeros(high - low, "f4"), self.chunk
        first, last = np.maximum(low, 0) // size, (high - 1) // size + 1
        keys = [k + first for k in np.ndindex(*np.maximum(last - first, 0))]
        reach = np.linalg.norm(size) / 2 + 4
        keys = [k for k in keys if needed((k + 0.5) * size, reach)]
        with ThreadPoolExecutor(6) as pool:
            for key, block in zip(keys, pool.map(self.block, keys)):
                at = key * size
                a, b = np.maximum(low, at), np.minimum(high, at + size)
                to = tuple(slice(*s) for s in zip(a - low, b - low))
                out[to] = block[tuple(slice(*s) for s in zip(a - at, b - at))]
        return out * (255 / 65535) if self.type.itemsize == 2 else out


def layers(volume, start, outward):
    """The frame of the papyrus layers at a point: two directions along them, one across."""
    low = np.floor(start).astype(int) - 24
    slope = np.gradient(gaussian_filter(volume.box(low, low + 49), 1.0))
    at = tuple(np.rint(start - low).astype(int))
    tensor = np.empty((3, 3))
    for i in range(3):
        for j in range(i, 3):
            mean = gaussian_filter(slope[i] * slope[j], 6.0)[at]
            tensor[i, j] = tensor[j, i] = mean
    n = np.linalg.eigh(tensor)[1][:, 2]
    n = -n if n @ outward < 0 else n
    up = np.array([1.0, 0, 0]) - n[0] * n
    if np.linalg.norm(up) < 0.2:
        up = np.array([0, 1.0, 0]) - n[1] * n
    up /= np.linalg.norm(up)
    return up, np.cross(n, up), n


def cut(volume, start, axes):
    """The CT around the start in that frame."""
    a, b, n = axes
    ends = (-REACH, REACH)
    corner = np.array(
        [
            start + i * a + j * b + k * n
            for i in ends
            for j in ends
            for k in (-DEEP, DEEP)
        ]
    )
    low = np.floor(corner.min(0)).astype(int) - 3
    high = np.ceil(corner.max(0)).astype(int) + 4

    def needed(middle, reach):  # a tilted block leaves the corners of its box empty
        away = np.abs(np.array(axes) @ (middle - start)) - reach
        return (away <= (REACH, REACH, DEEP)).all()

    ct = gaussian_filter(volume.box(low, high, needed), 0.7)
    height = np.arange(-DEEP, DEEP + 1)
    out = np.empty((len(CELLS), len(CELLS), len(height)), "f4")
    for i, u in enumerate(CELLS):
        at = start - low + u * a + CELLS[:, None, None] * b + height[None, :, None] * n
        line = map_coordinates(ct, at.reshape(-1, 3).T, order=1, mode="nearest")
        out[i] = line.reshape(len(CELLS), -1)
    return np.rint(out)


class Square:
    """The grid points up to a radius, and the sparse matrices that compare them."""

    def __init__(self, radius):
        half = min(MIDDLE, int(np.ceil(radius / STEP)) + 5)
        self.size = k = 2 * half + 1
        self.half = half
        self.window = (slice(MIDDLE - half, MIDDLE + half + 1),) * 2
        self.far = FAR[self.window]
        self.inside = (self.far <= radius) * 1.0
        self.number = g = np.arange(k * k).reshape(k, k)
        bends = vstack(
            [
                self.bend(g[:-2], g[1:-1], g[2:]),
                self.bend(g[:, :-2], g[:, 1:-1], g[:, 2:]),
            ]
        )
        # Stiff near the start, so that the point is never cut loose from its surroundings.
        near = bends.astype(bool) @ self.far.ravel() / 3
        calm = diags(1 + 30 * np.exp(-((near / 12) ** 2)))
        self.stiff = (0.05 * (bends.T @ calm @ bends)).tocsr()
        middle = g[half, half]
        self.pin = csr_matrix(([1e3], ([middle], [middle])), (k * k, k * k))
        self.wide = self.coarse()

    def matrix(self, points, values):
        n = points[0].size
        rows = np.tile(np.arange(n), len(points))
        data = np.repeat(np.array(values, float), n)
        at = np.concatenate([p.ravel() for p in points])
        return csr_matrix((data, (rows, at)), (n, self.size**2))

    def pair(self, a, b):
        return self.matrix((a, b), (-1, 1))

    def bend(self, a, b, c):
        return self.matrix((a, b, c), (1, -2, 1))

    def coarse(self, every=4):
        """From every fourth grid point to all of them, by bilinear interpolation."""
        k = self.size
        at = np.arange(k) / every
        i = np.floor(at).astype(int)
        part = at - i
        rows, columns = np.tile(np.arange(k), 2), np.r_[i, i + 1]
        line = csr_matrix(
            (np.r_[1 - part, part], (rows, columns)), (k, (k - 1) // every + 2)
        )
        both = kron(line, line).tocsr()
        return both[:, np.asarray(both.sum(0)).ravel() > 0]

    def solve(self, left, right, guess):
        if self.size < 70:
            return spsolve(left.tocsc(), right)
        left, wide = left.tocsr(), self.wide  # conjugate gradients, helped by an
        exact = splu((wide.T @ left @ wide).tocsc())  # exact solution on every fourth
        down, by = wide.T.tocsr(), 1 / left.diagonal()  # grid point
        help_ = LinearOperator(
            left.shape, lambda v: by * v + wide @ exact.solve(down @ v)
        )
        return cg(left, right, x0=guess, rtol=1e-4, maxiter=300, M=help_)[0]


def weights(half, width):
    w = np.exp(-0.5 * (np.arange(-half, half + 1) / width) ** 2)
    return w / w.sum()


def centred(profiles, w):
    """Depth profiles without their mean, and their size."""
    profiles = profiles - (profiles * w).sum(-1, keepdims=True)
    return profiles, np.sqrt((profiles * profiles * w).sum(-1))


def peak(score, shifts):
    """The best shift at every place, between two steps, and its score."""
    best = np.clip(score.argmax(-1), 1, len(shifts) - 2)
    x, y = np.indices(best.shape)
    left, top, right = (score[x, y, best + k] for k in (-1, 0, 1))
    bend = np.minimum(left - 2 * top + right, -1e-6)
    return shifts[best] + np.clip(0.5 * (left - right) / bend, -0.5, 0.5), top


def slopes(slab, square, height):
    """What slope the layers still have in the flattened CT, and how sure that is."""
    gu, gv, gh = np.gradient(slab)
    gu, gv = gu / STEP, gv / STEP
    tensor = np.empty((*height.shape, 3, 3))
    for i, one in enumerate((gu, gv, gh)):
        for j, two in enumerate((gu, gv, gh)):
            if j >= i:
                mean = gaussian_filter(one * two, (2.5, 2.5, 1.5))[..., SLAB]
                tensor[..., i, j] = tensor[..., j, i] = mean
    size, axes = np.linalg.eigh(tensor)
    n = axes[..., 2]
    n *= np.sign(n[..., 2:3] + 1e-12)
    steep = np.maximum(n[..., 2], 0.3)
    noise = max(0.05 * np.median(size[..., 2]), 1e-6)  # the CT may be empty here
    sure = np.clip((size[..., 2] - size[..., 1]) / (size[..., 2] + noise), 0, 1) ** 2
    sure = np.where(np.abs(height) >= DEEP - 2, 0, sure) * square.inside + 1e-4
    return -n[..., 0] / steep, -n[..., 1] / steep, sure


def links(slab, square, height, window):
    """Differences of the correction between grid points: from the slopes, and from depth profiles 8, 16 and 32 voxels apart."""
    p, q, sure = slopes(slab, square, height)
    g = square.number
    rows = [square.pair(g[:-1], g[1:]), square.pair(g[:, :-1], g[:, 1:])]
    say = [np.minimum(sure[:-1], sure[1:]), np.minimum(sure[:, :-1], sure[:, 1:])]
    want = [(p[:-1] + p[1:]) * STEP / 2, (q[:, :-1] + q[:, 1:]) * STEP / 2]
    half, width = window
    w, low = weights(half, width), SLAB - half
    smooth = gaussian_filter(slab, (1.5, 1.5, 0))
    profiles = [smooth[..., low + t : low + t + 2 * half + 1] for t in SHIFTS]
    profiles, size = centred(np.stack(profiles, 2), w)
    size, still = size + 1.0, len(SHIFTS) // 2
    for leap in (4, 8, 16):
        if leap >= square.half:
            continue
        for axis in (0, 1):
            one = tuple(slice(0, -leap) if k == axis else slice(None) for k in (0, 1))
            two = tuple(slice(leap, None) if k == axis else slice(None) for k in (0, 1))
            here, there = profiles[one][..., still, :], profiles[two]
            score = np.einsum("ijk,ijsk,k->ijs", here, there, w, optimize=True)
            score /= size[one][..., still, None] * size[two]
            shift, top = peak(score, SHIFTS)
            trust = np.clip((top - 0.6) / 0.4, 0, 1) ** 2
            trust = trust * np.minimum(square.inside[one], square.inside[two])
            rows.append(square.pair(g[one], g[two]))
            say.append(trust / 6)
            want.append(shift)
    say, want = (np.concatenate([v.ravel() for v in x]) for x in (say, want))
    return vstack(rows).tocsr(), say, want


def home(slab, square, weight):
    """Every place against the mean profile around the start, so that small errors cannot add up."""
    half, shifts = SLAB - 6, np.arange(-5, 6)
    w, smooth = weights(half, 5.0), gaussian_filter(slab, (2.5, 2.5, 0))
    core = np.exp(-0.5 * (square.far / 15) ** 2) * (square.far <= 30)
    mean = (core[..., None] * smooth).sum((0, 1)) / core.sum()
    mean, size = centred(mean[SLAB - half : SLAB + half + 1], w)
    mean = mean / (size + 1e-6)
    profiles = [smooth[..., SLAB - half + t : SLAB + half + 1 + t] for t in shifts]
    profiles, size = centred(np.stack(profiles, 2), w)
    shift, top = peak((profiles * (mean * w)).sum(-1) / (size + 1.0), shifts)
    say = weight * np.clip((top - 0.5) / 0.5, 0, 1) ** 2 * square.inside
    say = say / (1 + (shift / 3) ** 2) ** 2
    return say.ravel(), (say * shift).ravel()


def follow(ct, lift=0.0, window=(7, 4.0), same=0.0, radii=None):
    """Height of the start's own layer over the plane that the layers form at the start."""
    radii = radii or RADII
    height = np.full(FAR.shape, float(lift))
    levels = np.arange(-SLAB, SLAB + 1)
    for radius in radii:
        square = Square(radius)
        k, view = square.size, square.window
        i, j = np.mgrid[view]
        near = square.far.ravel() <= 12
        for _ in range(3):
            now = height[view]
            depth = np.clip(now[..., None] + DEEP + levels, 0, 2 * DEEP)
            at = (*(np.repeat(v[..., None], len(levels), 2) for v in (i, j)), depth)
            slab = map_coordinates(ct, at, order=1)
            rows, say, want = links(slab, square, now, window)
            hold, goal = np.zeros(k * k), np.zeros(k * k)
            if same and radius >= 46:
                hold, goal = home(slab, square, same)
            close, w, new = (abs(rows) @ near.astype(float)) > 0, say, None
            for _ in range(
                3
            ):  # links that no smooth surface can satisfy lose their say
                left = rows.T @ diags(w) @ rows + square.stiff + square.pin
                right = rows.T @ (w * want) - square.stiff @ now.ravel() + goal
                new = square.solve(left + diags(hold), right, new)
                w = np.where(close, say, say / (1 + (rows @ new - want) ** 2) ** 2)
            new = np.clip(new.reshape(k, k), -6, 6)
            height[view] = np.clip(now + new, -DEEP, DEEP)
            if np.abs(new)[square.far <= radius].max() < 0.3:
                break
        if radius < radii[-1]:  # the rim goes on outwards until the next circle
            edge = np.clip(np.arange(len(FAR)), view[0].start, view[0].stop - 1)
            outside = height[np.ix_(edge, edge)]
            outside[view] = height[view]
            height = outside
    return height - lift


def free_side(ct):
    """1 if the nearest gap lies outwards from the start, -1 if it lies inwards."""
    height, steps = follow(ct, radii=RADII[:3]), np.arange(-8, 8.01, 0.5)
    i, j = np.nonzero(FAR <= 24)
    depth = height[i, j][:, None] + DEEP + steps
    at = (*(np.repeat(v[:, None], len(steps), 1) for v in (i, j)), depth)
    w = np.exp(-0.5 * (FAR[i, j] / 9) ** 2)
    line = (w[:, None] * map_coordinates(ct, at, order=1)).sum(0) / w.sum()
    line = gaussian_filter1d(line, 1.5)
    dark = 1 - line / max(line[np.abs(steps) <= 1.5].max(), 1e-6)
    away = steps[(steps >= 1) & (steps <= 7)]
    nearer = np.exp(-(away - 1) / 6)
    out = (dark[(steps >= 1) & (steps <= 7)] * nearer).max()
    return np.sign(out - (dark[(steps <= -1) & (steps >= -7)][::-1] * nearer).max())


def vote(ct):
    """The median of all runs, and the share of the runs' surface near it, for circles of 0.5 to 2 mm."""
    side, heights = free_side(ct), []
    for run in RUNS:
        run = dict(run)
        lift = run.pop("outward", 0) + run.pop("gap", 0) * side
        heights.append(follow(ct, lift, **run))
    middle = np.median(heights, 0)
    close = np.abs(np.array(heights) - middle) <= AGREE
    return middle, lambda voxels: float(close[:, FAR <= voxels].mean())


def sheet(volume, start):
    """The sheet around a point (z y x, voxels of the level): its points, where it is known, and the runs' agreement."""
    # Outwards is away from the middle of the volume.
    outward = (start - np.array(volume.shape) / 2) * (0, 1, 1)
    axes = layers(volume, start, outward)
    height, agree = vote(cut(volume, start, axes))
    up, side, across = axes
    place = start + CELLS[:, None, None] * up + CELLS[None, :, None] * side
    # A sheet that leaves the block read around the start ends there.
    known = (FAR <= REACH) & (np.abs(height) < DEEP - 2)
    return place + height[..., None] * across, known, agree


def write(folder, place, known, agree, factor, micron):
    """The surface in full-size voxels of the volume."""
    place = place * factor + (factor - 1) / 2
    place[~known] = -1
    share = {f"{mm} mm": round(agree(mm * 1000 / micron), 3) for mm in (0.5, 1, 2)}
    about = {"scale": [1 / STEP / factor] * 2, "agreement": share}
    folder.mkdir(parents=True)
    for i, c in enumerate("zyx"):
        tifffile.imwrite(folder / f"{c}.tif", place[..., i].astype("f4"))
    inside = place[place[..., 0] > 0]
    box = [inside.min(0)[::-1].tolist(), inside.max(0)[::-1].tolist()]
    meta = {"format": "tifxyz", "type": "seg", "uuid": folder.stem, "bbox": box}
    (folder / "meta.json").write_text(json.dumps(meta | about))
    return share


def referee(place, known, marks, micron):
    """The mark this surface goes with, and how many um every mark lies from it."""
    fine = np.stack([zoom(place[..., k], 2, order=1) for k in range(3)], -1)
    tree = cKDTree(fine[zoom(known.astype(float), 2, order=1) > 0.999])
    away = {name: tree.query(point)[0] * micron for name, point in marks.items()}
    near = min(away, key=away.get)
    return near if away[near] <= MARK else "none", away


def main():
    cli = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    cli.add_argument("volume", help="OME-Zarr, web address or folder")
    cli.add_argument("out", type=Path)
    cli.add_argument("points", type=float, nargs="*", metavar="X Y Z")
    cli.add_argument("--places", type=Path, help="table of places where traces part")
    cli.add_argument("--only", nargs="+", default=[], help="just these places")
    cli.add_argument("--level", type=int, help="the one with voxels of about 9.6 um")
    a = cli.parse_args()
    if len(a.points) % 3 or not (a.points or a.places):
        cli.error("give points of three numbers, X Y Z, or --places")
    size = re.search(r"([\d.]+)um", a.volume)
    if a.level is None and not size:
        cli.error("no voxel size in the volume's name, so please give --level")
    if a.level is None:
        a.level = max(0, round(np.log2(9.6 / float(size[1]))))
    volume, factor = Volume(a.volume, a.level), 2**a.level
    micron = float(size[1]) * factor if size else 9.6

    def scaled(z, y, x):
        return (np.array([z, y, x], float) - (factor - 1) / 2) / factor

    jobs = [
        (f"x{x:.0f}_y{y:.0f}_z{z:.0f}", scaled(z, y, x), {})
        for x, y, z in zip(*[iter(a.points)] * 3)
    ]
    if a.places:
        table = {}
        with open(a.places, newline="") as f:
            for r in csv.DictReader(f):
                point = scaled(r["z"], r["y"], r["x"])
                table.setdefault(r["place"], {})[r["mark"]] = point
        for place in a.only or table:
            jobs.append((f"place_{place}", table[place].pop("P"), table[place]))
    a.out.mkdir(parents=True, exist_ok=True)
    for name, start, marks in jobs:
        folder = a.out / f"{name}.tifxyz"
        if folder.exists():
            print(f"{folder} is already there and was not made again", flush=True)
            continue
        low = np.floor(start).astype(int) - 2
        if not volume.box(low, low + 5).any():
            raise SystemExit(
                f"{name}: the scan is empty there. Are these its full-size voxels, in the order X Y Z?"
            )
        place, known, agree = sheet(volume, start)
        share = write(folder, place, known, agree, factor, micron)
        told = ", ".join(f"{v:.0%} within {k}" for k, v in share.items())
        print(f"{folder}: the six runs agree on {told}", flush=True)
        if marks:
            goes, away = referee(place, known, marks, micron)
            away = "; ".join(f"{k} {v:.0f}" for k, v in away.items())
            answers = a.out / "answers.csv"
            new = not answers.exists()
            with open(answers, "a", newline="") as f:
                rows = csv.writer(f, lineterminator="\n")
                if new:
                    rows.writerow(["place", "goes_with", "um_from_the_sheet"])
                rows.writerow([name.removeprefix("place_"), goes, away])
            print(f"  goes with {goes}. um from the sheet: {away}", flush=True)


if __name__ == "__main__":
    main()
