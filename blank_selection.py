"""Select half of existing blank proposals locally; never add a label."""

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.stats import rankdata

PLAN = json.loads(Path(__file__).with_name("blank_protocol.json").read_text())
TILE = PLAN["tile"]
WINDOW = PLAN["window"]


def _sums(a, positions):
    # Reconstruct the integer sums so numerical drift cannot break midrank ties.
    mean = uniform_filter(a, WINDOW, mode="constant", output=np.float64)
    return np.rint(mean[positions] * WINDOW**2)


def tiles(candidates, *maps):
    """Yield row-major coordinates and local means per nonempty quota."""
    if candidates.ndim != 2 or candidates.dtype != bool:
        raise ValueError("expected a 2D boolean proposal mask")
    for image in maps:
        if image.shape != candidates.shape or image.dtype != np.uint16:
            raise ValueError("expected aligned uint16 score maps")
    h, w = candidates.shape
    pad = WINDOW // 2
    for i in range(0, h, TILE):
        for j in range(0, w, TILE):
            r, c = np.nonzero(candidates[i : i + TILE, j : j + TILE])
            if not len(r):
                continue
            r += i
            c += j
            if any(not a[r, c].all() for a in maps):
                raise ValueError("a proposed blank has no score")
            if len(r) == 1:
                continue
            top, left = max(i - pad, 0), max(j - pad, 0)
            region = np.s_[top : i + TILE + pad, left : j + TILE + pad]
            pos = r - top, c - left
            means = []
            for a in maps:
                patch = a[region]
                means.append(_sums(patch, pos) / _sums(patch != 0, pos))
            yield (r, c), means


def lower_half(values):
    """Return floor(N/2) indices, taking the earliest candidates at the cutoff."""
    n = len(values) // 2
    cut = np.partition(values, n)[n]
    below = np.flatnonzero(values < cut)
    if len(below) == n:
        return below
    return np.concatenate((below, np.flatnonzero(values == cut)[: n - len(below)]))


def keep_blanks(candidates, scores, witness=None):
    """Keep the lowest local means, or combine two maps by midrank. Zero is unscored."""
    maps = (scores,) if witness is None else (scores, witness)
    keep = np.zeros_like(candidates)
    for (r, c), means in tiles(candidates, *maps):
        priority = means[0]
        if witness is not None:
            priority = rankdata(priority) + rankdata(means[1])
        chosen = lower_half(priority)
        keep[r[chosen], c[chosen]] = True
    return keep
