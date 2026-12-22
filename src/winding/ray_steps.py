"""Local phase-step proxy from a published spiral-fitting ray store, not a new fit."""

import json

import numpy as np
from scipy.spatial import cKDTree

from sources import digest, fetch


def closest(query, origin, step, offsets, positions):
    """One nearest crossing per (query, ray), within 48 voxels of a midpoint."""
    first = positions[offsets[:-1]]
    last = positions[offsets[1:] - 1]
    centres = origin + ((first + last) / 2)[:, None] * step
    radius = np.linalg.norm(step, axis=1) * (last - first) / 2 + 48
    near = query.query(centres, distance_upper_bound=radius.max() + 1)[0] <= radius + 1
    hits = []
    for start in range(0, len(origin), 25000):
        rays = np.flatnonzero(near[start : start + 25000]) + start
        if not len(rays):
            continue
        counts = offsets[rays + 1] - offsets[rays]
        line = np.repeat(rays, counts)
        ix = np.arange(len(line)) + np.repeat(
            offsets[rays + 1] - counts.cumsum(), counts
        )
        pts = origin[line] + positions[ix, None] * step[line]
        coo = query.sparse_distance_matrix(cKDTree(pts), 48, output_type="coo_matrix")
        if not coo.nnz:
            continue
        q, r = coo.row, line[coo.col]
        order = np.lexsort((coo.data, r, q))
        unique = np.r_[True, (np.diff(q[order]) != 0) | (np.diff(r[order]) != 0)]
        k = order[unique]
        hits.append(np.column_stack((q[k], r[k], coo.data[k])))
    return np.vstack(hits) if hits else np.empty((0, 3))


def ray_steps(edges, root, url=None, sha=None):
    """Take the median of up to five distinct nearby rays for each N×2×3 XYZ pair."""

    def get(name, expected):
        if url:
            return fetch(url + name, root / name, expected)
        path = root / name
        if expected and digest(path) != expected:
            raise ValueError(f"ray checksum mismatch: {name}")
        return path

    meta = json.loads(get("manifest.json", sha).read_text())
    if meta["coordinate_order"] != "zyx" or meta["format_version"] != 1:
        raise ValueError("unsupported ray coordinates")
    zyx = edges[..., ::-1]
    query = cKDTree(zyx.mean(1))
    stores, nearby = [], []
    for sid, shard in enumerate(meta["shards"]):

        def read(key, shard=shard):
            f = shard["arrays"][key]
            path = get(shard["name"] + "/" + f["file"], f["sha256"])
            return np.load(path, mmap_mode="r")

        o, s, offsets, t, levels = map(
            read,
            (
                "ray_origin_zyx",
                "ray_step_zyx",
                "crossing_offsets",
                "crossing_t",
                "crossing_level",
            ),
        )
        hits = closest(query, o, s, offsets, t)
        nearby.append(np.column_stack((hits, np.full(len(hits), sid))))
        stores.append((o, s, offsets, t, levels))
    hits = np.vstack(nearby)
    out = np.full(len(edges), np.nan)
    if not len(hits):
        return out
    hits = hits[np.lexsort((hits[:, 1], hits[:, 3], hits[:, 2], hits[:, 0]))]
    queries, starts, counts = np.unique(
        hits[:, 0].astype(int), return_index=True, return_counts=True
    )
    for q, begin, n in zip(queries, starts, counts):
        steps = []
        for _, r, _, sid in hits[begin : begin + min(n, 5)]:
            o, s, offsets, t, levels = stores[int(sid)]
            r = int(r)
            at = (zyx[q] - o[r]) @ s[r] / (s[r] @ s[r])
            span = slice(offsets[r], offsets[r + 1])
            a, b = np.interp(at, t[span], levels[span], left=np.nan, right=np.nan)
            if np.isfinite(a + b):
                steps.append(abs(b - a))
        if steps:
            out[q] = np.median(steps)
    return out
