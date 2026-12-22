"""Judge separate pieces against one reviewed chart; evaluation only, never detection."""

import numpy as np
from scipy.spatial import cKDTree

BATCH = 4096  # query vertices per projection batch
RADIUS = 30  # voxels from a valid cell centre


class Band:
    """One H×W×3 reference chart; its finite positive 4-valid cells are indexed once."""

    def __init__(self, grid):
        valid = (grid > 0).all(2) & np.isfinite(grid).all(2)
        i, j = np.nonzero(
            valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
        )
        centre = (grid[i, j] + grid[i + 1, j] + grid[i, j + 1] + grid[i + 1, j + 1]) / 4
        self.grid, self.i, self.j, self.tree = grid, i, j, cKDTree(centre)

    def project(self, points):
        """Invert nearby bilinear cells; reject off-chart and multiple-wrap matches."""
        result = np.full((len(points), 2), np.nan)
        if len(self.i):
            for s in range(0, len(points), BATCH):
                self._invert(points[s : s + BATCH], result[s : s + BATCH])
        return result

    def _invert(self, points, result):
        grid, i, j = self.grid, self.i, self.j
        d, idx = self.tree.query(points, k=min(16, len(i)), distance_upper_bound=RADIUS)
        row, rank = np.nonzero(np.isfinite(d.reshape(len(points), -1)))
        k = idx.reshape(len(points), -1)[row, rank]
        x, y = i[k], j[k]
        a = grid[x, y]
        b, c = grid[x + 1, y] - a, grid[x, y + 1] - a
        twist = grid[x + 1, y + 1] - a - b - c
        offset = points[row] - a
        u, v = np.full(len(row), 0.5), np.full(len(row), 0.5)
        for _ in range(4):
            du, dv = b + twist * v[:, None], c + twist * u[:, None]
            normal = np.cross(du, dv)
            residual = offset - b * u[:, None] - dv * v[:, None]
            denom = np.maximum((normal**2).sum(1), 1e-12)
            u += (np.cross(residual, dv) * normal).sum(1) / denom
            v += (np.cross(du, residual) * normal).sum(1) / denom
            np.clip(u, 0, 1, out=u)
            np.clip(v, 0, 1, out=v)
        distance = np.linalg.norm(
            offset - b * u[:, None] - (c + twist * u[:, None]) * v[:, None], axis=1
        )
        good = np.flatnonzero((distance <= 4) & (denom > 1e-8))
        order = good[np.argsort(distance[good], kind="stable")]
        best = order[np.unique(row[order], return_index=True)[1]]
        uv = np.column_stack((x + u, y + v))
        result[row[best]] = uv[best]
        far = np.linalg.norm(result[row[good]] - uv[good], axis=1) > 4
        result[row[good[far]]] = np.nan


def witness(band, xyz, base):
    """Judge 8-step row and column intervals of one raw component in one band.

    Returns flat C-order source indices of both endpoints and whether the chart
    contradicts them. Unjudged intervals are omitted; never pool bands.
    """
    lo, hi = band.tree.mins - RADIUS, band.tree.maxes + RADIUS
    near = base & ((xyz >= lo) & (xyz <= hi)).all(2)
    rows, cols = np.flatnonzero(near.any(1)), np.flatnonzero(near.any(0))
    if not len(rows):
        return np.empty(0, int), np.empty(0, int), np.empty(0, bool)
    # Judged windows have projected ends, so all of them lie inside this crop.
    box = np.s_[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    base, near = base[box], near[box]
    # shortcut: UV and window arrays span the crop (~50 B/vertex), chunk lines past ~1e8.
    uv = np.full(near.shape + (2,), np.nan)
    uv[near] = band.project(xyz[box][near])
    w = xyz.shape[1]
    parts = _intervals(base, uv, w, 1), _intervals(base.T, uv.transpose(1, 0, 2), 1, w)
    a, b, bad = (np.concatenate(p) for p in zip(*parts))
    origin = rows[0] * w + cols[0]
    return a + origin, b + origin, bad


def _intervals(base, uv, line, step):
    """Windows along axis 1: neighbour, 9 interval vertices, neighbour, all in base.

    line and step are the flat source strides across and along axis 1.
    """
    n = max(base.shape[1] - 10, 0)
    keep = base[:, :n].copy()
    for k in range(1, 11):
        keep &= base[:, k : k + n]
    before, first, last, after = (uv[:, k : k + n] for k in (0, 1, 9, 10))
    span = np.linalg.norm(last - first, axis=2)
    keep &= np.linalg.norm(first - before, axis=2) <= 3
    keep &= np.linalg.norm(last - after, axis=2) <= 3
    keep &= (span <= 16) | (span >= 40)
    r, t = np.nonzero(keep)
    a = r * line + (t + 1) * step
    return a, a + 8 * step, span[r, t] >= 40
