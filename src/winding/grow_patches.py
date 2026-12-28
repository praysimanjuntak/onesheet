# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy>=2.2", "scipy>=1.15", "tifffile>=2025.1", "rustworkx>=0.16", "libigl>=2.6", "threadpoolctl>=3.5",
# ]
# ///
"""Patches for a spiral fit, grown from the surface tracks Villa publishes. Fetches only the window you ask for."""

import argparse
import hashlib
import http.client
import io
import json
import os
import re
import struct
import sys
import threading
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from itertools import pairwise
from pathlib import Path

import numpy as np

TRACKS = "https://dl.ash2txt.org/datasets/spiral_datasets/"
GROWER = "https://raw.githubusercontent.com/ScrollPrize/villa/5a4388f08cc547e6a1a037f949173e731a3e7aa2/spiral-fitting/grow_track_graph.py"
GROWER_SHA256 = "8156f58f3a7cf1ff5301a211935e63280304328e729f4bbc6f4699dbb0c734e6"
# One request may name many ranges. The server allows 8 kB for their list.
LINKS, RANGES, PART = 16, 250, 1 << 22
POOL, LINK = ThreadPoolExecutor(LINKS), threading.local()


def links(url):
    page = urllib.request.urlopen(url, timeout=60).read().decode()
    return re.findall(r'class="link"><a href="([^".][^"]*)"', page)


def locate(name):
    """Address of a scroll's tracks up to `.vctracks` and `.crossings.npz`. A local copy works too."""
    if Path(name + ".vctracks").is_dir():
        return name
    scrolls = [h.strip("/") for h in links(TRACKS)]
    if name.split("/")[0] not in scrolls:
        raise SystemExit(f"No tracks for {name}. There are: {', '.join(scrolls)}")
    scans = [h for h in links(f"{TRACKS}{name}/") if h[:8].isdigit()]
    if len(scans) > 1:
        raise SystemExit("Choose a scan: " + ", ".join(f"{name}/{s}" for s in scans))
    folder = f"{TRACKS}{name}/{scans[0] if scans else ''}tracks/"
    ending = ".vctracks/"
    return folder + next(h for h in links(folder) if h.endswith(ending))[: -len(ending)]


def ask(path, ranges):
    """The answer to one request for several byte ranges, joined."""
    host, _, name = path.removeprefix("https://").partition("/")
    if getattr(LINK, "to", None) is None:  # stays open, a new one takes half a second
        LINK.to = http.client.HTTPSConnection(host, timeout=120)
    wanted = ",".join(f"{start}-{stop - 1}" for start, stop in ranges)
    LINK.to.request("GET", "/" + name, headers={"Range": "bytes=" + wanted})
    body = LINK.to.getresponse().read()
    if len(ranges) == 1:
        return body
    parts, at = [], 0
    for start, stop in ranges:  # each part comes behind its own small header
        head, at = at, body.index(b"\r\n\r\n", at) + 4
        if b"bytes %d-%d/" % (start, stop - 1) not in body[head:at]:
            raise http.client.HTTPException("wrong part")
        parts.append(body[at : at + stop - start])
        at += stop - start
    return b"".join(parts)


def read(path, ranges):
    """Byte ranges of a file, here or on the server, joined."""
    if not path.startswith("http"):
        with open(path, "rb") as f:
            return b"".join(
                f.read(stop - start) for start, stop in ranges if f.seek(start) >= 0
            )
    for wait in (1, 4, 16, 0):
        try:
            data = ask(path, ranges)
            if len(data) == sum(stop - start for start, stop in ranges):
                return data
            error = "incomplete answer"
        except (OSError, ValueError, http.client.HTTPException) as problem:
            error = repr(problem)
        LINK.to = None
        print(f"  {error}" + ", trying again" * (wait > 0))
        time.sleep(wait)
    raise SystemExit(f"Could not read {path}")


def take(path, kind, starts, stops, width=1, base=0):
    """Elements [start, stop) of a flat file, one ascending range after the other."""
    item = np.dtype(kind).itemsize * width
    a, b = base + starts * item, base + stops * item
    first = np.flatnonzero(
        np.r_[True, a[1:] > b[:-1] + 256]
    )  # a part's header is as long
    ends = np.r_[b[first[1:] - 1], b[-1]]
    jobs, size = [[]], 0
    for begin, end in zip(a[first].tolist(), ends.tolist()):
        for start in range(begin, end, PART):
            stop = min(start + PART, end)
            if jobs[-1] and (len(jobs[-1]) == RANGES or size + stop - start > PART):
                jobs.append([])
                size = 0
            jobs[-1].append((start, stop))
            size += stop - start
    total = (ends - a[first]).sum()
    if total > 5e6:
        print(f"  {path.rsplit('/', 1)[1]}: {total / 1e6:.0f} MB", flush=True)
    blob = memoryview(b"".join(POOL.map(lambda job: read(path, job), jobs)))
    begins = np.r_[0, np.cumsum(ends - a[first])][:-1] - a[first]
    shift = np.repeat(begins, np.diff(np.r_[first, len(a)]))
    out = b"".join(blob[x:y] for x, y in zip(a + shift, b + shift))
    return np.frombuffer(out, kind).reshape((-1, width) if width > 1 else -1)


class Ranged(io.RawIOBase):
    """A file, here or on a server, of which only the parts that are read get fetched."""

    def __init__(self, path):
        self.path, self.at = path, 0
        if path.startswith("http"):
            head = urllib.request.Request(path, method="HEAD")
            self.size = int(
                urllib.request.urlopen(head, timeout=60).headers["Content-Length"]
            )
        else:
            self.size = os.path.getsize(path)

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.at = offset + (0, self.at, self.size)[whence]
        return self.at

    def readinto(self, buffer):
        data = read(self.path, [(self.at, min(self.at + len(buffer), self.size))])
        buffer[: len(data)] = data
        self.at += len(data)
        return len(data)


def arrays(path):
    """Type, first byte and shape of every array in an uncompressed NPZ."""
    found = {}
    with zipfile.ZipFile(io.BufferedReader(Ranged(path), 1 << 16)) as archive:
        for info in archive.infolist():
            with archive.open(info) as f:
                np.lib.format.read_magic(f)
                shape, _, kind = np.lib.format.read_array_header_1_0(f)
                header = f.tell()
            at = info.header_offset
            names = struct.unpack("<HH", read(path, [(at + 26, at + 30)]))
            found[info.filename[:-4]] = kind, at + 30 + sum(names) + header, shape
    return found


def window(source, z0, z1, out):
    """Write the tracks that lie wholly in [z0, z1), and their crossings, in Villa's own format."""
    packed, npz = source + ".vctracks/", source + ".crossings.npz"
    about = packed + "metadata.json"
    tracks = json.loads(read(about, [(0, Ranged(about).size)]))["track_count"]
    where = arrays(npz)
    if where["offsets"][2] != (tracks + 1,):
        raise SystemExit("These crossings belong to other tracks")
    z = take(packed + "z_bounds.i32", "<i4", np.array([0]), np.array([tracks]), 2)
    rows = np.flatnonzero((z[:, 0] >= z0) & (z[:, 1] < z1))
    if not len(rows):
        raise SystemExit(f"No tracks there, only from z {z.min()} to {z.max()}")
    if z0 < z.min() or z1 - 10 > z.max():
        print(f"Tracks reach only from z {z.min()} to {z.max()}", flush=True)
    z = z[rows]
    edges = np.union1d(rows, rows + 1)
    first, last = np.searchsorted(edges, rows), np.searchsorted(edges, rows + 1)

    ends = take(packed + "offsets.i64", "<i8", edges, edges + 1)
    lo, hi = ends[first], ends[last]
    points = take(packed + "coordinates.i32", "<i4", lo, hi, 3)
    offsets = np.r_[0, np.cumsum(hi - lo)]
    # Lengths along each track follow from its points, so they need no download.
    moves = np.diff(points, axis=0, prepend=points[:1])
    steps = np.sqrt(np.einsum("ij,ij->i", moves, moves, dtype=float))
    steps[offsets[:-1]] = 0
    along = np.empty_like(steps)
    # Track by track, so the sums equal Villa's to the last bit.
    for a, b in pairwise(offsets):
        np.cumsum(steps[a:b], out=along[a:b])
    del moves, steps
    folder = out / "tracks.dbm.vctracks"
    folder.mkdir(parents=True, exist_ok=True)
    points.tofile(folder / "coordinates.i32")
    offsets.astype("<i8").tofile(folder / "offsets.i64")
    along[offsets[1:] - 1].astype("<f8").tofile(folder / "arclengths.f64")
    take(packed + "family_codes.i8", "i1", rows, rows + 1).tofile(
        folder / "family_codes.i8"
    )
    rows.astype("<u8").tofile(folder / "source_ids.u64")  # the row in the published set
    z.tofile(folder / "z_bounds.i32")  # not for the grower, but lattice-unroll reads it

    def crossing(name, starts, stops):
        kind, base, _ = where[name]
        return take(npz, kind, starts, stops, base=base)

    ends = crossing("offsets", edges, edges + 1)
    lo, hi = ends[first], ends[last]
    partners = crossing("partners", lo, hi)
    place = np.searchsorted(rows, partners)
    inside = rows[np.minimum(place, len(rows) - 1)] == partners
    owner = np.repeat(np.arange(len(rows)), hi - lo)[inside]
    here = crossing("self_local", lo, hi)[inside]
    np.savez(
        out / "tracks.dbm.crossings.npz",
        source_ids=rows.astype("<u8"),
        offsets=np.r_[0, np.cumsum(np.bincount(owner, minlength=len(rows)))],
        partners=place[inside].astype("<i4"),
        self_local=here,
        partner_local=crossing("partner_local", lo, hi)[inside],
        positions=along[offsets[owner] + here],
    )
    print(f"{len(rows)} tracks, {len(owner) // 2} crossings", flush=True)
    count = {"track_count": len(rows), "point_count": len(points), "version": 1}
    return count | {"source": source, "z": [z0, z1]}


def longest_first(tracks, *, excluded, **_):
    """Seeds from the longest 5% of the tracks: the longest of every 150-voxel cube, then the second longest, and so
    on. Long tracks give clean patches, and going round the cubes spreads them over the window."""
    length = np.asarray(tracks.arclengths)
    middle = (tracks.offsets[:-1] + tracks.offsets[1:]) // 2
    cube = np.unique(tracks.coordinates[middle] // 150, axis=0, return_inverse=True)[1]
    cutoff = np.quantile(length, 0.95)
    order = np.lexsort((-length, cube))
    order = order[length[order] >= cutoff]
    place = np.arange(len(order)) - np.searchsorted(cube[order], cube[order])
    order = order[np.lexsort((-length[order], place))]
    seeds = order[~np.isin(order, list(excluded))]
    return seeds, float(cutoff), len(length), len(order)


class Progress(io.TextIOBase):
    """The grower reports every seed it drops. That goes to a log, the screen only counts patches."""

    def __init__(self, log):
        self.log, self.screen = log, sys.stdout

    def write(self, text):
        self.log.write(text)
        done = text.partition("/")[0]
        if done.startswith("[") and done.endswith("00"):
            print(f"  {done[1:]} patches", file=self.screen, flush=True)
        return len(text)


def villa_grower(folder):
    """Villa's own patch grower, in the version the published tests used, with our order of seeds."""
    path = folder / "grow_track_graph.py"
    if not path.exists():
        path.write_bytes(urllib.request.urlopen(GROWER, timeout=60).read())
    if hashlib.sha256(path.read_bytes()).hexdigest() != GROWER_SHA256:
        raise SystemExit(f"{path} is not the tested version, delete it and try again")
    sys.path.insert(0, str(folder.resolve()))  # the worker processes inherit this
    import grow_track_graph

    grow_track_graph.random_top_arclength_rows = longest_first
    grown, log = grow_track_graph.previously_used_seed_rows, folder / "grow.log"

    def tried(patches, tracks):
        """Starts of earlier runs. One that gave no patch then gives none now."""
        failed = (
            re.findall(r"seed (\d+) discarded", log.read_text()) if log.exists() else ()
        )
        return grown(patches, tracks) | set(map(int, failed))

    grow_track_graph.previously_used_seed_rows = tried
    return grow_track_graph.main


def areas(patches, source):
    """The size of every patch in cm2. Each gets the name of its scan, by which clean_mesh.py knows its voxels."""
    scan, sizes = re.search(r"/(\d{14})/", source), []
    for file in patches.glob("*/meta.json"):
        meta = json.loads(file.read_text())
        sizes.append(meta["area_cm2"])
        if scan and "volume" not in meta:
            file.write_text(json.dumps(meta | {"volume": scan[1]}, indent=2))
    return sizes


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "scroll", help="PHerc0139, or PHerc0841/20260319124803 to choose a scan"
    )
    cli.add_argument("z0", type=int)
    cli.add_argument("z1", type=int, help="in voxels of the tracks, about 9 microns")
    cli.add_argument("out", type=Path)
    cli.add_argument(
        "--count",
        type=int,
        default=1000,
        help="patches to grow, run again for more. 0 only fetches the tracks",
    )
    cli.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    a = cli.parse_args()
    if a.z1 - a.z0 < 900:
        print(
            "Take 900 slices or more. Only tracks that lie wholly between yours are used,"
            " so in fewer most patches stay too small",
            flush=True,
        )
    source, about = locate(a.scroll), a.out / "tracks.dbm.vctracks/metadata.json"
    if not about.exists():
        # Written last, so a half-fetched window is never taken for a finished one.
        about.write_text(json.dumps(window(source, a.z0, a.z1, a.out)))
    held = json.loads(about.read_text())
    if [held["source"], *held["z"]] != [source, a.z0, a.z1]:
        raise SystemExit(f"{a.out} already holds z {held['z']} of {held['source']}")
    if not a.count:
        return
    grow = villa_grower(a.out)
    rule = f"--min-size 0.1 --random-count {a.count}"
    names = "tracks.dbm.vctracks", "tracks.dbm.crossings.npz", "patches"
    with open(a.out / "grow.log", "a") as log, redirect_stdout(Progress(log)):
        grow(
            [str(a.out / n) for n in names]
            + rule.split()
            + ["--workers", str(a.workers)]
        )
    sizes = areas(a.out / "patches", source)
    if not sizes:
        raise SystemExit("No patch reached 0.1 cm2. More slices give larger ones")
    print(
        f"{len(sizes)} patches in {a.out / 'patches'}, {sum(sizes):.0f} cm2 with overlaps"
    )
    print(
        f"They fit the scan of {source.rsplit('/', 1)[1]}, not a later reconstruction of it"
    )


if __name__ == "__main__":
    main()
