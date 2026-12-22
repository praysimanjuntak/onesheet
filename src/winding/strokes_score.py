"""Evaluate ink-anchored paths against three reference charts, never used in extraction."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from bridge import HOME
from bridge import PLAN as BRIDGE
from sources import digest, fetch, mesh
from strokes import PLAN, PROTOCOL, cut, document


def project(points, grid):
    """Invert nearby bilinear cells; reject off-chart and multiple-wrap matches."""
    valid = (grid > 0).all(2) & np.isfinite(grid).all(2)
    i, j = np.nonzero(valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:])
    centre = (grid[i, j] + grid[i + 1, j] + grid[i, j + 1] + grid[i + 1, j + 1]) / 4
    d, idx = cKDTree(centre).query(points, k=min(16, len(i)), distance_upper_bound=30)
    row, rank = np.nonzero(np.isfinite(d.reshape(len(points), -1)))
    k = idx.reshape(len(points), -1)[row, rank]
    x, y = i[k], j[k]
    a = grid[x, y]
    b, c = grid[x + 1, y] - a, grid[x, y + 1] - a
    twist = grid[x + 1, y + 1] - a - b - c
    offset = points[row] - a
    u, v = np.full(len(row), 0.5), np.full(len(row), 0.5)
    for _ in range(4):
        du, dv = b + twist * v[:, None], c + twist * u[:, None]
        normal = np.cross(du, dv)
        residual = offset - b * u[:, None] - dv * v[:, None]
        denom = np.maximum((normal**2).sum(1), 1e-12)
        u += (np.cross(residual, dv) * normal).sum(1) / denom
        v += (np.cross(du, residual) * normal).sum(1) / denom
        np.clip(u, 0, 1, out=u)
        np.clip(v, 0, 1, out=v)
    distance = np.linalg.norm(
        offset - b * u[:, None] - (c + twist * u[:, None]) * v[:, None], axis=1
    )
    good = np.flatnonzero((distance <= 4) & (denom > 1e-8))
    order = good[np.argsort(distance[good], kind="stable")]
    best = order[np.unique(row[order], return_index=True)[1]]
    uv = np.column_stack((x + u, y + v))
    result = np.full((len(points), 2), np.nan)
    result[row[best]] = uv[best]
    far = np.linalg.norm(result[row[good]] - uv[good], axis=1) > 4
    result[row[good[far]]] = np.nan
    return result


def score(xyz, pairs):
    support = np.zeros(len(pairs), bool)
    conflict = np.zeros_like(support)
    hashes = hashlib.sha256()
    root = json.loads(BRIDGE.read_text())["source"] + PLAN["reference"]
    for band in PLAN["bands"]:
        folder = HOME / PLAN["reference"] / band
        for axis in "xyz":
            name = axis + ".tif"
            path = fetch(root + band + "/" + name, folder / name)
            hashes.update((digest(path) + "\n").encode())
        uv = project(xyz, mesh(folder))
        distance = np.linalg.norm(uv[pairs[:, 1]] - uv[pairs[:, 0]], axis=1)
        support |= distance < 4
        conflict |= distance > 20
    if hashes.hexdigest() != PLAN["bands_sha256_chain"]:
        raise ValueError("unexpected review surfaces")
    return support & ~conflict, conflict


def main():
    with np.load(HOME / "paths.npz") as data:
        xyz, pairs, ok, ends, names = (
            data[k] for k in ("xyz", "pairs", "keep", "ends", "names")
        )
    support, conflict = score(xyz, pairs)
    within = (xyz[:, 2] >= 15500) & (xyz[:, 2] < 16500)
    in_zone = within[pairs].all(1)
    length = np.linalg.norm(xyz[pairs[:, 0]] - xyz[pairs[:, 1]], axis=1) * 0.0096
    starts = np.r_[0, ends[:-1] + 1]
    breaks = np.union1d(ends, pairs[~ok, 0])
    count = np.diff(np.r_[-1, breaks])
    emitted = np.repeat(count >= 4, count)[pairs[:, 0]] & ok

    def metrics(mask):
        return {
            "edges": int(mask.sum()),
            "length_mm": round(float(length[mask].sum()), 3),
            "supported": int(support[mask].sum()),
            "contradictory": int(conflict[mask].sum()),
            "unresolved": int((~support[mask] & ~conflict[mask]).sum()),
        }

    # Post-score release filter. Only complete runs with every edge supported.
    paths = list(zip(names, np.split(xyz, ends[:-1] + 1), strict=True))
    selected = cut(paths, ok & support)
    proposal = HOME / "onesheet_supported.json"
    proposal.write_text(
        json.dumps(document(selected), separators=(",", ":"), allow_nan=False) + "\n"
    )
    np.savez(HOME / "review.npz", supported=support, contradictory=conflict)
    report = {
        "protocol_sha256": digest(PROTOCOL),
        "post_score_selection": {
            "strips": len(selected),
            "points": sum(len(p) for _, p in selected),
            "file_sha256": digest(proposal),
        },
        "file_sha256": digest(HOME / "onesheet_strokes.json"),
        "before_strips": len(starts),
        "after_strips": int((count >= 4).sum()),
        "before": metrics(np.ones_like(ok)),
        "ct_rejected": metrics(~ok),
        "after": metrics(emitted),
        "review_window_before": metrics(in_zone),
        "review_window_after": metrics(emitted & in_zone),
    }
    segment = np.repeat([str(k).split("-")[0] for k in names], ends - starts)
    report["by_segment"] = {
        sid: metrics(emitted & (segment == sid)) for sid in PLAN["segments"]
    }
    print(report)
    Path("results/strokes.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
