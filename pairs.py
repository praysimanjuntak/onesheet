"""Build sheet-specific targets and mutually matched cross-sheet controls."""

import itertools
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree

from sources import ROOT, TRAIN, chunk


def samples(block):
    prefix = "_".join(map(str, block["index"]))
    for i, sid in enumerate(block["segments"]):
        with np.load(ROOT / "samples" / block["scroll"] / f"{prefix}_{sid}.npz") as f:
            yield i, sid, f["xyz"], f["normal"], f["state"], f["rc"]


def profile(ct, xyz, normal, offsets):
    points = xyz[:, None] + normal[:, None] * np.asarray(offsets, "f4")[None, :, None]
    return map_coordinates(
        ct, points[..., ::-1].transpose(2, 0, 1), order=1, output="f4"
    )


def estimate_orientation(blocks):
    # A winding's vertex order is not a universal front/back convention. Decide
    # on the higher-density side per mesh once, using training geometry only.
    evidence = defaultdict(list)
    for b in blocks:
        if b["split"] != "train":
            continue
        ct = chunk(b["scroll"], b["index"])
        for _, sid, xyz, normal, _, _ in samples(b):
            v = profile(ct, xyz[::20], normal[::20], [-4, -3, -2, -1, 1, 2, 3, 4])
            evidence[sid].append(v[:, 4:].mean(1) - v[:, :4].mean(1))
    return {
        sid: float(np.concatenate(values).mean()) for sid, values in evidence.items()
    }


def snap(ct, xyz, normal):
    # Find a material entry near the mesh; stop rather than chase a different
    # wrap. This is a geometric anchor, not a measurement of ink thickness.
    v = profile(ct, xyz, normal, np.arange(-6, 7))
    delta, contrast, good = entry_offsets(v)
    return xyz + normal * delta[:, None], contrast, good


def entry_offsets(v):
    """Estimate entry from 13 samples at signed integer offsets -6..6."""
    windows = np.lib.stride_tricks.sliding_window_view(v, 7, axis=1)
    left, right = windows[:, :, :3].mean(2), windows[:, :, -3:].mean(2)
    steps = np.arange(-3, 4, dtype="f4")
    contrast = right - left
    choice = np.argmax(contrast - 3 * np.abs(steps), axis=1)
    j = np.arange(len(v)), choice
    good = (contrast[j] >= 24) & (right[j] >= 84) & (left[j] <= 90)
    delta = steps[choice] + 0.5
    return delta, contrast[j], good


def match(ct, xyz, normals, segments):
    """Reject duplicate traces, grazing matches and unresolved or multiple gaps."""
    indices = {s: np.flatnonzero(segments == s) for s in np.unique(segments)}
    trees = {s: cKDTree(xyz[i]) for s, i in indices.items()}
    candidates = []
    duplicate = np.zeros(len(xyz), bool)
    for a, b in itertools.combinations(indices, 2):
        ia, ib = indices[a], indices[b]
        dist, nn = trees[b].query(xyz[ia])
        rev, rn = trees[a].query(xyz[ib])
        duplicate[ia[dist < 5]] = True
        duplicate[ib[rev < 5]] = True
        keep = (dist >= 8) & (dist <= 36) & (rn[nn] == np.arange(len(ia)))
        candidates.append(np.stack([ia[keep], ib[nn[keep]]], axis=1))
    if not candidates:
        return np.empty((0, 2), dtype=int), duplicate
    ij = np.concatenate(candidates)
    i, j = ij.T
    delta = xyz[j] - xyz[i]
    unit = delta / np.linalg.norm(delta, axis=1, keepdims=True)
    forward = (unit * normals[i]).sum(1)
    reverse = (unit * normals[j]).sum(1)
    aligned = (
        (np.abs(forward) >= 0.92) & (np.abs(reverse) >= 0.92) & (forward * reverse > 0)
    )
    ij[forward < 0] = ij[forward < 0, ::-1]
    i, j = ij[aligned & ~duplicate[ij].any(1)].T
    # Traverse from first front face through paper and air to the next.
    # Require exactly one resolved high-to-low transition, with a trough;
    # a single maximum in CT or an unlabeled neighbor is never ground truth.
    v = profile(ct, xyz[i], xyz[j] - xyz[i], np.linspace(0, 1, 33))
    smooth = gaussian_filter1d(v, 1.35, axis=1)
    material = smooth[:, 3:14].max(1)
    trough = smooth[:, 14:31].min(1)
    level = (material + trough) / 2
    high = smooth > level[:, None]
    drops = (high[:, 2:30] & ~high[:, 3:31]).sum(1)
    clear = (material >= 84) & (trough <= 80) & (material - trough >= 35) & (drops == 1)
    return np.stack([i[clear], j[clear]], axis=1), duplicate


def build(task):
    b, orientation = task
    ct = chunk(b["scroll"], b["index"])
    rows = []
    for i, sid, xyz, n, state, rc in samples(b):
        if abs(orientation.get(sid, 0)) < 3:
            continue
        if orientation[sid] < 0:
            n *= -1
        rows.append((np.full(len(xyz), i, "u1"), xyz, n, state, rc))
    if not rows:
        return None
    seg, source, normals, state, rc = (
        np.concatenate(v) for v in zip(*rows, strict=True)
    )
    xyz, contrast, good = snap(ct, source, normals)
    # Identify duplicated surfaces before discarding uncertain or ambiguous labels.
    ij, dup = match(ct, xyz, normals, seg)
    valid = good & ~dup & ((state == 1) | (state == 3))
    # No two labels, even from the same mesh, may occupy the same voxel.
    _, inverse, counts = np.unique(
        np.rint(xyz).astype("i2"), return_inverse=True, return_counts=True, axis=0
    )
    valid &= counts[inverse] == 1
    pairs = ij[valid[ij].all(1)]
    y = (state[valid] == 3).astype("u1")
    if min(y.sum(), len(y) - y.sum()) < 24:
        return None
    pairs = (np.cumsum(valid) - 1)[pairs].astype("i4")
    site = f"{b['scroll']}_" + "_".join(map(str, b["index"]))
    np.savez(
        ROOT / "points" / (site + ".npz"),
        xyz=xyz[valid],
        source=source[valid],
        normal=normals[valid],
        segment=seg[valid],
        rc=rc[valid],
        y=y,
        contrast=contrast[valid],
        pairs=pairs,
    )
    return dict(
        b,
        site=site,
        sampled=len(state),
        uncertain=int(((state & 1) == 0).sum()),
        duplicates=int(dup.sum()),
        supported=len(y),
        ink=int(y.sum()),
        classes=np.bincount(y[pairs].sum(1).astype(int), minlength=3).tolist(),
    )


def main():
    blocks = json.loads((ROOT / "blocks.json").read_text())
    out = ROOT / "points"
    out.mkdir(exist_ok=True)
    orientation = estimate_orientation(blocks)
    (out / "orientation.json").write_text(json.dumps(orientation, indent=2) + "\n")
    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(build, ((b, orientation) for b in blocks)))
    rows = [r for r in results if r is not None]
    (out / "sites.json").write_text(json.dumps(rows, indent=2) + "\n")
    for obj in TRAIN:
        for part in ("train", "test"):
            subset = [r for r in rows if r["scroll"] == obj and r["split"] == part]
            print(
                obj,
                part,
                len(subset),
                "sites",
                sum(r["supported"] for r in subset),
                "points",
                np.sum([r["classes"] for r in subset], axis=0),
                "00,01/10,11 pairs",
            )


if __name__ == "__main__":
    main()
