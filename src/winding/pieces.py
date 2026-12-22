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
