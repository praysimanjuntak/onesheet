"""Signed normal-offset voxel targets beside published surface anchors.

`troughs` is the frozen 9B contrast selection. `triples` is the v0.7 gap rule:
CT-checked blank and ink offsets paired within a 32-cubed target cell, signed
step and gray bin, each with a blind ink offset at the same step and cell drawn
without reading CT. Voxels are nearest-even global ZYX minus the cube origin.
"""

import numpy as np
from scipy.spatial import cKDTree

STEPS = np.array([-6, -5, -4, -3, 3, 4, 5, 6], "i1")
NEIGHBORS = np.vstack((np.eye(3, dtype=int), -np.eye(3, dtype=int)))
CELL = 32


def offsets(xyz, n, origin):
    """(N, 8, 3) local voxels at every signed step along each normal."""
    return (
        np.rint(xyz[:, None] + STEPS[None, :, None] * n[:, None]).astype("i4") - origin
    )


def inside(v, shape, margin=0):
    return ((v >= margin) & (v < np.subtract(shape, margin))).all(-1)


def cells(voxel):
    """Flat 32-cubed cell index of local voxels in a 128-cubed block."""
    return np.ravel_multi_index((voxel // CELL).T, (128 // CELL,) * 3)


def leading(x, other):
    """Per run of equal sorted x, its first rows up to that value's count in other."""
    rank = np.arange(len(x)) - np.searchsorted(x, x)
    return rank < np.searchsorted(other, x, "right") - np.searchsorted(other, x)


def gap_mask(ct, voxel_zyx, anchors):
    """Which proposed negatives pass the native CT and surface-clearance checks?

    Use local integer ZYX voxels and all known local surface positions in the
    same frame. False means leave unsupervised, not a new positive or a blank.
    """
    v = np.asarray(voxel_zyx)
    if ct.ndim != 3 or ct.dtype != np.uint8:
        raise ValueError("expected a native uint8 ZYX CT block")
    if v.ndim != 2 or v.shape[1] != 3 or v.dtype.kind not in "iu":
        raise ValueError("expected integer (N, 3) local candidate voxels")
    if not len(anchors):
        raise ValueError("surface anchors required for the clearance check")
    return _eligible(ct, v, anchors, low=1)


def _eligible(ct, v, anchors, low):
    # Only the original v0.5 run permits zero-valued CT.
    ok = inside(v, ct.shape, 1)
    gray = ct[tuple(v[ok].T)]
    ok[ok] = (gray >= low) & (gray <= 60)
    pos = v[ok].astype(np.intp, copy=False)
    keep = np.ones(len(pos), bool)
    for offset in NEIGHBORS:
        near = ct[tuple((pos + offset).T)]
        keep &= (near >= low) & (near <= 80)
    keep[keep] = cKDTree(anchors).query(pos[keep], distance_upper_bound=2.5)[0] >= 2.5
    ok[ok] = keep
    return ok


def checked(ct, v, y, anchors, low):
    """Darkest eligible voxel per parent, then first parent per voxel, in voxel order."""
    i, j = np.nonzero(_eligible(ct, v, anchors, low))
    voxel = v[i, j]
    gray = ct[tuple(voxel.T)]
    # Reject opposite-parent collisions before choosing the darkest eligible site.
    keys = np.ravel_multi_index(voxel.T, ct.shape)
    conflict = np.intersect1d(keys[y[i] == 1], keys[y[i] == 0])
    ids = np.flatnonzero(~np.isin(keys, conflict))
    order = ids[np.lexsort((j[ids], gray[ids], i[ids]))]
    best = order[np.unique(i[order], return_index=True)[1]]
    best = best[np.unique(keys[best], return_index=True)[1]]
    return i[best], j[best], voxel[best], gray[best]


def spread(codes, ink):
    """(pairs, 2) ink and blank rows with equal codes, by ascending code.

    Spread the larger side across its row order rather than taking one edge.
    """
    order = np.lexsort((~ink, codes))  # each code's ink rows, then its blank rows
    unique, group = np.unique(codes, return_inverse=True)
    a = np.bincount(group[ink], minlength=len(unique))
    b = np.bincount(group[~ink], minlength=len(unique))
    m = np.minimum(a, b)
    start = np.cumsum(a + b) - a - b
    g = np.repeat(np.arange(len(m)), m)
    k = np.arange(len(g)) - np.repeat(np.cumsum(m) - m, m)
    left = start[g] + k * a[g] // m[g]
    right = start[g] + a[g] + k * b[g] // m[g]
    return order[np.column_stack((left, right))]


def troughs(ct, xyz, n, y, anchors, origin):
    """Candidate air only. Guard the rounded voxel, not merely its floating-point parent."""
    v = offsets(xyz, n, origin)
    if v.min() < 1 or v.max() > 126:
        raise ValueError("normal line leaves its training cube")
    i, j, voxel, gray = checked(ct, v, y, anchors, low=0)
    z = spread(j * 8 + gray // 8, y[i] == 1)
    return i[z], voxel[z].astype("u1"), gray[z], STEPS[j[z[:, 0]]]


def triples(ct, xyz, n, y, anchors, origin, rng):
    """One site's extra parent, voxel, gray and step; columns blind, blank, ink.

    Checked pairs use densities 1..60 and neighbours 1..80, spread within each
    32-cubed target cell, signed step and 8-level gray bin. Each pair's blind
    target is an ink parent's offset at the same step in the same cell, drawn
    without CT and never a rounded known voxel or a used blind voxel. Pairs left
    without one are dropped from every arm.
    """
    v = offsets(xyz, n, origin)
    i, j, voxel, gray = checked(ct, v, y, anchors, low=1)
    cell = cells(voxel)
    ink, blank = spread((cell * 8 + j) * 8 + gray // 8, y[i] == 1).T
    pair_cell, pair_step = cell[ink], j[ink]
    # Blind pool: every in-cube ink offset, shuffled once.
    q, s = np.nonzero((y == 1)[:, None] & inside(v, ct.shape))
    shuffle = rng.permutation(len(q))
    q, s = q[shuffle], s[shuffle]
    w = v[q, s]
    home = cells(w)
    key = np.ravel_multi_index(w.T, ct.shape)
    # Same float32 global sum as the points table, so base rows match voxel_zyx.
    known = np.rint(anchors + origin.astype("f4")).astype("i4") - origin
    veto = np.zeros(ct.size, bool)
    veto[np.ravel_multi_index(known[inside(known, ct.shape)].T, ct.shape)] = True
    blind = np.full(len(ink), -1)
    for k in range(len(STEPS)):
        # Consume each cell's pool in shuffled order, once per free voxel.
        c = np.flatnonzero(s == k)
        c = c[np.argsort(home[c], kind="stable")]
        c = c[~veto[key[c]]]
        c = c[np.sort(np.unique(key[c], return_index=True)[1])]
        p = np.flatnonzero(pair_step == k)
        taken = c[leading(home[c], pair_cell[p])]
        blind[p[leading(pair_cell[p], home[c])]] = taken
        veto[key[taken]] = True
    keep = blind >= 0
    b, ink, blank = blind[keep], ink[keep], blank[keep]
    parent = np.column_stack((q[b], i[blank], i[ink])).astype("i4")
    target = np.stack((w[b], voxel[blank], voxel[ink]), 1).astype("u1")
    level = np.column_stack((ct[tuple(w[b].T)], gray[blank], gray[ink]))
    return parent, target, level, STEPS[j[ink]]
