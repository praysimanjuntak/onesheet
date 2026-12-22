"""Evaluate ink-anchored paths against three reference charts, never used in extraction."""

import hashlib
import json
from pathlib import Path

import numpy as np

from bridge import HOME
from bridge import PLAN as BRIDGE
from piece_witness import Band
from sources import digest, fetch, mesh
from strokes import PLAN, PROTOCOL, cut, document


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
        uv = Band(mesh(folder)).project(xyz)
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
