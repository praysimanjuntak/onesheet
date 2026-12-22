"""Cut traces finely enough to feed a spiral fit without checking them by hand.

v0.12 kept long pieces whole. A fit does not need long pieces: it needs pieces that stay on one sheet.
"""

import numpy as np

from pieces import footprint, quad_mask, separate
from slip import confidence, either, kept_steps

CUTOFF, LEAST = 0.4, 100


def big(labels, least):
    """Drop pieces with fewer quads than this."""
    quads = np.where(quad_mask(labels), labels[:-1, :-1], 0)
    keep = np.bincount(quads.ravel(), minlength=int(labels.max()) + 1) >= least
    keep[0] = False
    return np.where(keep[labels], labels, 0)


def clean(xyz, normals, rho, spikes=None):
    """Piece number of every vertex, 0 where dropped. No vertex moves.

    `spikes` are v0.11's edge maps, if already at hand.
    """
    normals_known = np.isfinite(normals).all(-1)
    spikes = confidence(xyz, normals) if spikes is None else spikes
    score = either(kept_steps(xyz, normals, rho), spikes)
    known = footprint(xyz) & normals_known & np.isfinite(rho)
    return big(separate(known, score, CUTOFF), LEAST)
