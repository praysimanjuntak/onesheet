"""Native 9x9x9 CT cubes for the matched pilot, from public pinned blocks only.

`train` cuts points[selected] from one verified 128^3 block per training cube;
`0841`/`1447` rebuild both endpoints of every Duet pair from the pinned CT
allow-list, streaming blocks in a spatial sweep. Centres are the nearest-even
global voxels. No class inputs, no CT cache; output is renamed when complete.
"""

import argparse
import json
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import numpy as np
from numpy.lib.format import open_memmap
from requests.exceptions import ChunkedEncodingError, ConnectionError, Timeout

from ct_boxes import assemble, coords
from depth_external import QUERIES, boxes
from depth_rays import sites
from duet import PACK
from pack import PACK as ORIGINAL
from sources import ROOT, digest, verified_block, volume
from split74 import EXCLUDE

HOME = ROOT / "matched"
POINTS = HOME / "points.npz"
SIDE = 9
HALF = SIDE // 2
ATTEMPTS = 3


def patches(ct, local_zyx):
    """Native uint8 (N, 9, 9, 9) ZYX cubes centred on the nearest-even voxels.

    Rounding is not invariant to odd origins, so callers pass globally rounded
    integer centres minus the volume origin.
    """
    centre = np.rint(local_zyx)
    if not np.all((centre >= HALF) & (centre < np.subtract(ct.shape, HALF))):
        raise ValueError("9-voxel window leaves the CT volume")
    z, y, x = centre.astype(np.intp).T - HALF
    return np.lib.stride_tricks.sliding_window_view(ct, (SIDE,) * 3)[z, y, x]


def fetch(spec):
    """A verified block, retrying only transport failures; hash errors propagate."""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return verified_block(spec)
        except (ChunkedEncodingError, ConnectionError, Timeout) as exc:
            if attempt == ATTEMPTS:
                raise
            print(spec["site"], "attempt", attempt, "failed:", exc, flush=True)


@contextmanager
def threads(workers):
    """Bounded request pool; queued requests are cancelled if the run stops."""
    pool = ThreadPoolExecutor(workers)
    try:
        yield pool
    finally:
        pool.shutdown(cancel_futures=True)


@contextmanager
def output(name, shape, *, expected=None):
    """Install the completed array only after checking any pinned digest."""
    HOME.mkdir(parents=True, exist_ok=True)
    dest = HOME / f"{name}.npy"
    tmp = dest.with_suffix(".tmp.npy")
    try:
        out = open_memmap(tmp, mode="w+", dtype=np.uint8, shape=shape)
        yield out
        out.flush()
        sha = digest(tmp)
        if expected is not None and sha != expected:
            raise ValueError(f"unexpected digest for {dest.name}: {sha}")
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    print(name, "saved", shape, "sha256", sha, flush=True)


def allowed():
    """Public v0.4 training cubes in provenance order, minus split74.EXCLUDE."""
    if (
        digest(ORIGINAL / "provenance.json")
        != "02949e5f63d502cc6c339304a463009c1e4613be99f667704b8fd610d301129d"
    ):
        raise ValueError("expected the original OneSheet provenance")
    rows = [s for s in sites() if s["split"] == "train" and s["site"] not in EXCLUDE]
    if len(rows) != 327:
        raise ValueError("expected 327 public training cubes")
    return {s["site"]: s for s in rows}


def cube(spec, centres):
    """Cut one cube's selected points from its single verified block."""
    return patches(fetch(spec), centres - np.multiply(spec["index"], 128))


def training_points(*extra):
    """Validate the shared site order before indexing points for CT or STOS."""
    specs = allowed()
    print("points sha256", digest(POINTS), flush=True)
    with np.load(POINTS) as f:
        if f["site"].tolist() != list(specs):
            raise ValueError(
                "points must list allowed training cubes in provenance order"
            )
        d = {k: f[k] for k in ("offsets", "zyx", "selected", *extra)}
    offsets = d["offsets"]
    if offsets[0] or offsets[-1] != len(d["selected"]) or np.any(np.diff(offsets) < 0):
        raise ValueError("points offsets are not prefix counts")
    return specs.values(), d


def train(workers):
    """Write train.npy in points[selected] order."""
    specs, d = training_points()
    rows = np.r_[0, np.cumsum(d["selected"])][d["offsets"]]
    centres = np.rint(d["zyx"][d["selected"]]).astype("i4")
    jobs = [
        (s, slice(a, b))
        for s, a, b in zip(specs, rows[:-1], rows[1:], strict=True)
        if b > a
    ]
    print(len(jobs), "training cubes,", len(centres), "selected points", flush=True)
    with (
        output("train", (len(centres), SIDE, SIDE, SIDE)) as out,
        threads(workers) as pool,
    ):
        cubes = pool.map(lambda job: cube(job[0], centres[job[1]]), jobs)
        for n, ((_, span), values) in enumerate(zip(jobs, cubes, strict=True), 1):
            out[span] = values
            if n % 25 == 0 or n == len(jobs):
                print("train", n, "of", len(jobs), "cubes", flush=True)


def plan(obj):
    """Globally rounded pinned endpoints; review cells as tight boxes in sweep order."""
    qpath, cpath = PACK / f"{obj}-queries.npz", PACK / f"{obj}-ct.json"
    if (digest(qpath), digest(cpath)) != QUERIES[obj]:
        raise ValueError("expected v0.4 queries and CT manifest")
    with np.load(qpath) as q:
        zyx = q["zyx"]
    meta = json.loads(cpath.read_text())
    if meta["base"] != volume(obj) + "/0/":
        raise ValueError("unexpected CT volume")
    centre = np.rint(zyx).astype("i4")
    cells = []
    for ids, _ in boxes(zyx):
        c = centre[ids]
        cells.append((ids, (c.min((0, 1)) - HALF, c.max((0, 1)) + HALF + 1)))
    slugs = {k: "/".join(map(str, k)) for _, box in cells for k in coords(box)}
    if obj == "1447" and max((k[0] + 1) * 128 for k in slugs) > 16198:
        raise ValueError("reserved CT chunk")
    if not meta["chunks"].keys() >= set(slugs.values()):
        raise ValueError("CT block outside the pinned allow-list")
    specs = {
        k: {"scroll": obj, "site": s, "index": k, "ct_sha256": meta["chunks"][s]}
        for k, s in slugs.items()
    }
    # Sweep the longest axis first so only a thin slab of blocks is held.
    lows = np.array([box[0] for _, box in cells]) // 128
    axes = np.argsort(lows.min(0) - lows.max(0), kind="stable")
    return centre, [cells[i] for i in np.lexsort(lows[:, axes[::-1]].T)], specs


def evaluate(obj, workers):
    """Write <obj>.npy as (pairs, A/B, 9, 9, 9) in stored query order."""
    centre, cells, specs = plan(obj)
    first, last = {}, {}
    for j, (_, box) in enumerate(cells):
        for k in coords(box):
            first.setdefault(k, j)
            last[k] = j
    order, starts = list(first), list(first.values())
    print(f"{obj}: {len(cells)} cells, {len(order)} CT blocks", flush=True)
    live, sent, peak = {}, 0, 0
    with (
        output(obj, (len(centre), 2, SIDE, SIDE, SIDE)) as out,
        threads(workers) as pool,
    ):
        for j, (ids, box) in enumerate(cells):
            # Request blocks in first-use order, at most `workers` ahead of need.
            stop = bisect_right(starts, j) + workers
            for k in order[sent:stop]:
                live[k] = pool.submit(fetch, specs[k])
            sent = max(sent, stop)
            peak = max(peak, len(live))
            ct = assemble(box, lambda k: live[k].result())
            local = (centre[ids] - box[0]).reshape(-1, 3)
            out[ids] = patches(ct, local).reshape(len(ids), 2, SIDE, SIDE, SIDE)
            for k in coords(box):
                if last[k] == j:
                    del live[k]  # not needed again in this sweep
            if (j + 1) % 16 == 0 or j + 1 == len(cells):
                print(
                    f"{obj}: {j + 1}/{len(cells)} cells, peak {peak} blocks", flush=True
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=("train", *QUERIES))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.target == "train":
        train(args.workers)
    else:
        evaluate(args.target, args.workers)


if __name__ == "__main__":
    main()
