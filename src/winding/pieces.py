"""Same-winding crop proposals on the quads Villa can actually sample."""

import numpy as np
from scipy import ndimage as ndi

EIGHT = np.ones((3, 3), bool)


def quad_mask(vertices):
    """Bool validity for four-corner interpolation, or equality within one piece."""
    a = vertices[:-1, :-1]
    return (
        (a > 0)
        & (a == vertices[1:, :-1])
        & (a == vertices[:-1, 1:])
        & (a == vertices[1:, 1:])
    )


def components(valid, *, largest=False):
    """Return original-grid vertex IDs. Eight-neighbour quad components cannot share a vertex."""
    return label_quads(quad_mask(valid), largest)


def label_quads(quads, largest=False):
    q, count = ndi.label(quads, structure=EIGHT)
    labels = np.zeros((q.shape[0] + 1, q.shape[1] + 1), np.int32)
    if count:
        sizes = np.bincount(q.ravel(), minlength=count + 1)
        sizes[0] = 0
        if largest:
            q = q == sizes.argmax()
        else:
            keep = sizes >= 16
            q = (keep * keep.cumsum(dtype=np.int32))[q]
        for r in (0, 1):
            for c in (0, 1):
                target = labels[r : r + q.shape[0], c : c + q.shape[1]]
                np.maximum(target, q, out=target)
    return labels


def footprint(xyz):
    """One default erosion, full z range, largest connected set of quads only."""
    eroded = ndi.binary_erosion(np.isfinite(xyz).all(-1), border_value=0)
    return components(eroded, largest=True) != 0


def endpoints(maps):
    h, v = maps
    values = np.zeros((h.shape[0], h.shape[1] + 1), np.float32)
    for a, score in (
        (values[:, :-1], h),
        (values[:, 1:], h),
        (values[:-1], v),
        (values[1:], v),
    ):
        np.maximum(a, score, out=a)
    return values


def select(available, values, weak, strong):
    """Remove seed endpoints and nearby lower-confidence continuations of the same seam."""
    wall = available & (values >= strong)
    if weak < strong:
        wall = ndi.binary_propagation(
            wall, structure=np.ones((5, 5), bool), mask=available & (values >= weak)
        )
    return components(available & ~wall)


def restore(available, maps, cores, strong):
    """Reclaim the margin, without letting two cores join through a lateral path."""
    labels = cores.copy()
    neighbours = ndi.generate_binary_structure(2, 1)
    sentinel = int(labels.max()) + 1
    for _ in range(3):
        hi = ndi.maximum_filter(labels, footprint=neighbours)
        lo = ndi.minimum_filter(
            np.where(labels, labels, sentinel), footprint=neighbours
        )
        grow = available & (labels == 0) & (lo == hi)
        if not grow.any():
            break
        labels[grow] = hi[grow]
    # A seam can end inside one piece. Never restore both ends of such a strong edge.
    remove = np.zeros_like(available)
    for v, mask, score in ((labels, remove, maps[0]), (labels.T, remove.T, maps[1].T)):
        jump = (score >= strong) & (v[:, :-1] == v[:, 1:])
        mask[:, :-1] |= jump
        mask[:, 1:] |= jump
    labels[remove] = 0
    return label_quads(quad_mask(labels))


def crossings(maps, cutoff, least=3, strong=0):
    """Edges where a jump peaks, kept only in seams of at least `least` such edges.

    A score spreads over neighbouring edges, so only its peak along the row counts. A
    sheet switch runs on over several rows; noise is often a single edge. `strong` asks
    every seam for one edge that high, however weak the rest of it.
    """
    rows, cols = (
        (m >= cutoff) & (m == ndi.maximum_filter1d(m, 5, axis=axis))
        for m, axis in zip(maps, (1, 0))
    )
    near = ndi.binary_dilation(endpoints((rows, cols)) > 0, EIGHT)
    seam, count = ndi.label(near, EIGHT)
    ids = np.r_[seam[:, :-1][rows], seam[:-1][cols]]
    highest = np.zeros(count + 1)
    np.maximum.at(highest, ids, np.r_[maps[0][rows], maps[1][cols]])
    real = (np.bincount(ids, minlength=count + 1) >= least) & (highest >= strong)
    return rows & real[seam[:, :-1]], cols & real[seam[:-1]]


def opposite(available, peaks):
    """Vertex pairs either side of every jump, three steps out where they are available."""
    ids = np.arange(available.size).reshape(available.shape)
    pairs = []
    for ok, flat, peak in (
        (available, ids, peaks[0]),
        (available.T, ids.T, peaks[1].T),
    ):
        i, j = np.nonzero(peak)
        sides = []
        for first, away in ((j, -1), (j + 1, 1)):
            side = np.full(len(j), -1)
            for step in (0, 1, 2):
                c = first + away * step
                inside = (c >= 0) & (c < ok.shape[1])
                inside[inside] = ok[i[inside], c[inside]]
                side[inside] = flat[i[inside], c[inside]]
            sides.append(side)
        both = (sides[0] >= 0) & (sides[1] >= 0)
        pairs.append(np.column_stack(sides)[both])
    return np.vstack(pairs)


def separate(available, maps, cutoff, strong=0):
    """Join vertices quietest edge first, but never the two sides of a strong jump.

    A mutex watershed (Wolf et al., ECCV 2018) whose only exclusions are the strong jumps.
    Unlike a wall of removed vertices it cannot leak round the end of a seam. Vertices on
    the jump itself lie between two sheets, so no piece keeps them.
    """
    peaks = crossings(maps, cutoff, strong=strong)
    ids = np.arange(available.size).reshape(available.shape)
    a = np.concatenate((ids[:, :-1].ravel(), ids[:-1].ravel()))
    b = np.concatenate((ids[:, 1:].ravel(), ids[1:].ravel()))
    score = np.concatenate((maps[0].ravel(), maps[1].ravel()))
    good = available.ravel()
    linked = good[a] & good[b]
    order = np.flatnonzero(linked)[np.argsort(score[linked], kind="stable")]
    parent, size, never = list(range(available.size)), [1] * available.size, {}
    for rule, pair in enumerate(opposite(available, peaks).tolist()):
        for vertex in pair:
            never.setdefault(vertex, set()).add(rule)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for p, q in zip(a[order].tolist(), b[order].tolist()):
        p, q = find(p), find(q)
        if p == q:
            continue
        if size[p] < size[q]:
            p, q = q, p
        mine, other = never.get(p, set()), never.get(q, set())
        if not mine.isdisjoint(other):
            continue
        parent[q] = p
        size[p] += size[q]
        if other:
            # Grow the larger set; the smaller one is no longer reachable.
            small, large = sorted((mine, other), key=len)
            large |= small
            never[p] = large
    labels = np.zeros(available.size, np.int64)
    where = np.flatnonzero(good)
    labels[where] = [find(x) + 1 for x in where.tolist()]
    labels = labels.reshape(available.shape)
    jump = ndi.binary_dilation(endpoints(peaks) > 0) & (endpoints(maps) >= cutoff)
    labels[jump] = 0
    return label_quads(quad_mask(labels))


def tiled(base):
    labels = np.zeros(base.shape, np.int32)
    offset = 0
    for i in range(0, base.shape[0], 32):
        for j in range(0, base.shape[1], 32):
            block = labels[i : i + 32, j : j + 32]
            block[:] = components(base[i : i + 32, j : j + 32])
            present = block > 0
            if present.any():
                block[present] += offset
                offset = int(block.max())
    return labels
