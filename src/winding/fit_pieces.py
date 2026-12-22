"""Cut traces finely enough to feed a spiral fit without checking them by hand, then rejoin.

v0.12 kept long pieces whole. A fit needs pieces that stay on one sheet. So cut at every weak sign of a
jump, then count the sheets climbed across each cut and rejoin the two sides where the count is zero.
"""

from itertools import pairwise

import numpy as np
from scipy import ndimage as ndi

from pieces import footprint, label_quads, quad_mask, separate
from slip import climb, confidence, either, kept_steps, outward

CUTOFF, LEAST = 0.3, 100
SIDE, GAP = 5, 14  # vertices read on each side of a cut, and the widest cut crossed
CROSSINGS, SHEETS, AGREE = 5, 0.3, 0.7


def big(labels, least):
    """Drop pieces with fewer quads than this."""
    quads = np.where(quad_mask(labels), labels[:-1, :-1], 0)
    keep = np.bincount(quads.ravel(), minlength=int(labels.max()) + 1) >= least
    keep[0] = False
    return np.where(keep[labels], labels, 0)


def along_rows(labels, xyz, normals, rho):
    """(piece, next piece, sheets climbed, row, last column, first column) where a row changes piece.

    Height gained across the sheet times sheets per voxel counts the sheets climbed.
    """
    step = climb(xyz, normals) * np.fmax((rho[:, :-1] + rho[:, 1:]) / 2, 0)
    hole = ~np.isfinite(step)
    first = np.zeros((len(xyz), 1))
    height = np.concatenate((first, np.where(hole, 0, step).cumsum(1)), 1)
    holes = np.concatenate((first.astype(int), hole.cumsum(1)), 1)
    for i, line in enumerate(labels):
        on = np.flatnonzero(line)
        for a, b in pairwise(on):
            if line[a] == line[b] or b - a > GAP or holes[i, a] != holes[i, b]:
                continue
            before = np.arange(max(a - SIDE + 1, 0), a + 1)
            after = np.arange(b, min(b + SIDE, len(line)))
            before = before[
                (line[before] == line[a]) & (holes[i, before] == holes[i, a])
            ]
            after = after[(line[after] == line[b]) & (holes[i, after] == holes[i, b])]
            if min(len(before), len(after)) >= 3:
                rise = np.median(height[i, after]) - np.median(height[i, before])
                yield int(line[a]), int(line[b]), float(rise), i, int(a), int(b)


def seams(labels, xyz, normals, rho):
    """For every two pieces that face each other across a cut: sheet counts and the vertices between."""
    normals = outward(xyz, normals)
    found = {}
    for p, q, rise, i, a, b in along_rows(labels, xyz, normals, rho):
        key, rise = ((p, q), rise) if p < q else ((q, p), -rise)
        found.setdefault(key, []).append((rise, np.s_[i, a : b + 1]))
    turned = xyz.swapaxes(0, 1), normals.swapaxes(0, 1), rho.T
    for p, q, rise, j, a, b in along_rows(labels.T, *turned):
        key, rise = ((p, q), rise) if p < q else ((q, p), -rise)
        found.setdefault(key, []).append((rise, np.s_[a : b + 1, j]))
    return found


def rejoin(labels, found, known):
    """Join pieces with no sheet between them, surest first, and give them back the cut vertices.

    Two groups stay apart if any of their pieces are half a sheet or more from each other.
    """
    count = int(labels.max()) + 1
    root = np.arange(count)
    members, apart = {i: {i} for i in range(count)}, {i: set() for i in range(count)}
    same, between = [], np.zeros(labels.shape, bool)
    for (a, b), crossing in found.items():
        rise = np.array([c[0] for c in crossing])
        if len(rise) < CROSSINGS:
            continue
        middle, agree = abs(np.median(rise)), (abs(rise) < SHEETS).mean()
        if middle < SHEETS and agree >= AGREE:
            same.append((-len(rise) * agree, a, b))
        elif middle > 0.5:
            apart[a].add(b)
            apart[b].add(a)
    for _, a, b in sorted(same):
        p, q = int(root[a]), int(root[b])
        if p == q or apart[p] & members[q] or apart[q] & members[p]:
            continue
        for i in members[q]:
            root[i] = p
        members[p] |= members.pop(q)
        apart[p] |= apart.pop(q)
        for _, where in found[a, b]:
            between[where] = True
    out = root[labels]
    cross = ndi.generate_binary_structure(2, 1)
    for _ in range(8):
        high = ndi.maximum_filter(out, footprint=cross)
        low = ndi.minimum_filter(np.where(out, out, count), footprint=cross)
        grow = known & between & (out == 0) & (low == high)
        if not grow.any():
            break
        out[grow] = high[grow]
    return label_quads(quad_mask(out))


def clean(xyz, normals, rho, spikes=None):
    """Piece number of every vertex, 0 where dropped. No vertex moves.

    `spikes` are v0.11's edge maps, if already at hand.
    """
    known = footprint(xyz) & np.isfinite(normals).all(-1) & np.isfinite(rho)
    spikes = confidence(xyz, normals) if spikes is None else spikes
    cut = separate(known, either(kept_steps(xyz, normals, rho), spikes), CUTOFF)
    return big(rejoin(cut, seams(cut, xyz, normals, rho), known), LEAST)


def fine(xyz, normals, rho, spikes=None):
    """The first recipe of fit_protocol.json: cut at 0.4, rejoin nothing."""
    known = footprint(xyz) & np.isfinite(normals).all(-1) & np.isfinite(rho)
    spikes = confidence(xyz, normals) if spikes is None else spikes
    return big(separate(known, either(kept_steps(xyz, normals, rho), spikes), 0.4), 100)
