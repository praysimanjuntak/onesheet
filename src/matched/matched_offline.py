"""Lossless compact form of the matched evaluation cubes: each voxel once per cell.

For every `matched_ct.plan` cell, in plan order, the stream holds the union of its
pairs' 9^3 windows as raw uint8 in ascending C order over the cell box; no header.
`pack` writes data/matched/<obj>-voxels.bin from <obj>.npy; `unpack` rebuilds
<obj>.npy and renames it only if its SHA-256 matches results/matched-hashes.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from matched_ct import HALF, HOME, QUERIES, SIDE, output, plan
from sources import digest

HASHES = Path("results/matched-hashes.json")


def windows(a):
    """Writable 9^3 windows of a cell array, indexed by their low corners."""
    return np.lib.stride_tricks.sliding_window_view(a, (SIDE,) * 3, writeable=True)


def footprint(centres, cells):
    """Per cell: pair ids, window corners in its box and the union of the windows."""
    for ids, (lo, hi) in cells:
        corners = tuple((centres[ids] - lo - HALF).reshape(-1, 3).T)
        mask = np.zeros(np.subtract(hi, lo), bool)
        windows(mask)[corners] = True
        yield ids, corners, mask


def compact(centres, cells, patches, stream):
    """Write each cell's touched voxels once, as uint8 in ascending C order."""
    for ids, corners, mask in footprint(centres, cells):
        cell = np.empty(mask.shape, np.uint8)
        windows(cell)[corners] = patches[ids].reshape(-1, SIDE, SIDE, SIDE)
        stream.write(cell[mask])


def expand(centres, cells, stream, out):
    """Inverse of compact into out; the stream must hold exactly the touched voxels."""
    for ids, corners, mask in footprint(centres, cells):
        n = np.count_nonzero(mask)
        data = stream.read(n)
        if len(data) != n:
            raise ValueError("voxel stream is too short")
        cell = np.empty(mask.shape, np.uint8)
        cell[mask] = np.frombuffer(data, np.uint8)
        out[ids] = windows(cell)[corners].reshape(len(ids), 2, SIDE, SIDE, SIDE)
    if stream.read(1):
        raise ValueError("voxel stream has trailing bytes")


def pack(obj):
    """Write <obj>-voxels.bin from the finished <obj>.npy, renamed when complete."""
    centres, cells, _ = plan(obj)
    patches = np.load(HOME / f"{obj}.npy", mmap_mode="r")
    dest = HOME / f"{obj}-voxels.bin"
    tmp = dest.with_suffix(dest.suffix + ".part")
    with tmp.open("wb") as f:
        compact(centres, cells, patches, f)
    tmp.replace(dest)
    print(obj, "packed", dest.stat().st_size, "bytes, sha256", digest(dest), flush=True)


def unpack(obj, sha):
    """Rebuild <obj>.npy from its voxels; nothing is replaced unless the SHA matches."""
    centres, cells, _ = plan(obj)
    with (
        (HOME / f"{obj}-voxels.bin").open("rb") as f,
        output(obj, (len(centres), 2, SIDE, SIDE, SIDE), expected=sha) as out,
    ):
        expand(centres, cells, f, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pack", "unpack"))
    if parser.parse_args().action == "pack":
        for obj in QUERIES:
            pack(obj)
    else:
        hashes = json.loads(HASHES.read_text())
        for obj in QUERIES:
            unpack(obj, hashes[f"{obj}.npy"])


if __name__ == "__main__":
    main()
