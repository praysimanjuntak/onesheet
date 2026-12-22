"""Rectina / vesuvius-lite v0.8.0 robust_mad for uint8 CT tiles, using NumPy only."""

import numpy as np


def robust_u8(tile):
    if tile.dtype != np.uint8 or not tile.size:
        raise ValueError("expected a nonempty uint8 tile")
    counts = np.bincount(tile.reshape(-1), minlength=256)
    levels = np.arange(256) / 255.0

    def quantile(values, weights, q):
        rank = (tile.size - 1) * q
        i = int(rank)
        a, b = values[
            weights.cumsum().searchsorted([i, min(i + 1, tile.size - 1)], side="right")
        ]
        # Interpolate from the nearer endpoint, as NumPy's linear percentile does.
        r = rank - i
        return a + (b - a) * r if r < 0.5 else b - (b - a) * (1 - r)

    levels = levels.clip(quantile(levels, counts, 0.01), quantile(levels, counts, 0.99))
    center = quantile(levels, counts, 0.5)
    dev = abs(levels - center)
    order = dev.argsort()
    scale = 1.4826 * quantile(dev[order], counts[order], 0.5)
    if scale < 1e-6:
        # Lite falls back to the population deviation of the *unclipped* input.
        scale = np.std(tile.astype("f8") / 255.0)
        if scale < 1e-6:
            scale = np.ptp(levels) / 2 if np.ptp(levels) >= 2e-6 else 1.0
    return ((levels - center) / scale).astype("f4")[tile]
