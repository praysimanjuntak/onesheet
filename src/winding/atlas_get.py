# /// script
# requires-python = ">=3.12"
# dependencies = ["duckdb>=1.4", "numpy>=2.2"]
# ///
"""Fetch the ATLAS-15k patches (Qual, MIT) that lie in given slices, for plans/atlas_judge.py.

uv run atlas_get.py OUT PHerc0139:4500:6000 PHerc0814:10500:11500
Writes OUT/<scroll>.npz with every second node (4 voxels apart), its normal and the number of its patch.
"""

import json
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

import duckdb
import numpy as np

HOME = "https://huggingface.co/datasets/Qualzz20/ATLAS-15k/resolve/main/"
TREE = "https://huggingface.co/api/datasets/Qualzz20/ATLAS-15k/tree/main/data"


def nodes(x, y, z):
    grid = np.stack([np.array(c, "f4") for c in (z, y, x)], -1)
    grid[~(grid > 0).all(-1)] = np.nan
    down, right = np.full_like(grid, np.nan), np.full_like(grid, np.nan)
    down[2:-2] = grid[4:] - grid[:-4]
    right[:, 2:-2] = grid[:, 4:] - grid[:, :-4]
    normal = np.cross(down, right)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    grid, normal = grid[::2, ::2], normal[::2, ::2]
    whole = np.isfinite(grid).all(-1) & np.isfinite(normal).all(-1)
    return grid[whole], normal[whole]


def main(out, *windows):
    out.mkdir(parents=True, exist_ok=True)
    want = {w.split(":")[0]: tuple(map(int, w.split(":")[1:])) for w in windows}
    with urllib.request.urlopen(TREE) as page:
        files = [HOME + f["path"] for f in json.load(page)]
    db = duckdb.connect()
    db.execute("INSTALL httpfs; LOAD httpfs; SET memory_limit = '6GB'")
    index = db.execute(
        "SELECT scroll, box_min_xyz[3], box_max_xyz[3], filename, file_row_number "
        "FROM read_parquet(?, filename = true, file_row_number = true)",
        [files],
    ).fetchall()
    rows, found = defaultdict(list), defaultdict(list)
    for scroll, low, high, file, row in index:
        if scroll in want and high > want[scroll][0] and low < want[scroll][1]:
            rows[file].append(row)
    for file, numbers in rows.items():
        picked = ",".join(map(str, numbers))
        query = (
            "SELECT scroll, scan, id, x, y, z FROM read_parquet(?, file_row_number = true) "
            f"WHERE file_row_number IN ({picked})"
        )
        for scroll, scan, name, *xyz in db.execute(query, [file]).fetchall():
            found[scroll].append((name, scan, *nodes(*xyz)))
        print(file.rsplit("/", 1)[1], len(numbers), "patches", flush=True)
    for scroll, patches in found.items():
        names, scans, points, normals = zip(*patches)
        np.savez(
            out / f"{scroll}.npz",
            points=np.concatenate(points),
            normals=np.concatenate(normals).astype("f4"),
            owner=np.repeat(np.arange(len(points)), [len(p) for p in points]),
            ids=np.array(names),
            scan=scans[0],
        )
        print(scroll, len(names), "patches in", scans[0].split("/")[-2], flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), *sys.argv[2:])
