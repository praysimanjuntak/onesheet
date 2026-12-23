"""Cut traces finely enough to feed a spiral fit without checking them by hand.

v0.12 kept long pieces whole. A fit does not need long pieces: it needs pieces that stay on one sheet.
"""

import numpy as np

from pieces import footprint, quad_mask, separate
from slip import confidence, either, kept_steps


def big(labels, least):
    """Drop pieces with fewer quads than this."""
    quads = np.where(quad_mask(labels), labels[:-1, :-1], 0)
    keep = np.bincount(quads.ravel(), minlength=int(labels.max()) + 1) >= least
    keep[0] = False
    return np.where(keep[labels], labels, 0)


def clean(xyz, normals, rho, spikes=None, weak=0.35, strong=1, least=50):
    """Piece number of every vertex, 0 where dropped. No vertex moves.

    A cut needs one spot at a published cutoff (`strong`) and follows the seam from there down to
    `weak`. `spikes` are v0.11's edge maps, if already at hand. `least` is in quads.
    """
    known = footprint(xyz) & np.isfinite(normals).all(-1) & np.isfinite(rho)
    spikes = confidence(xyz, normals) if spikes is None else spikes
    score = either(kept_steps(xyz, normals, rho), spikes)
    return big(separate(known, score, weak, strong), least)
