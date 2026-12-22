"""Cut sheet changes corroborated along parallel paths. Input points/normals in XYZ."""

import numpy as np
from scipy.spatial import cKDTree


def along_rows(points, normals):
    """Per-edge confidence in voxels of coherent travel across the sheet normal."""
    step = np.diff(points, axis=1)
    a, b = normals[:, :-1], normals[:, 1:]
    sign = np.where(np.einsum("ijk,ijk->ij", a, b) < 0, -1, 1)
    signed = np.einsum("ijk,ijk->ij", step, a + sign[..., None] * b) / 2
    best = np.zeros(signed.shape, dtype="f4")
    for span in (1, 2, 4, 6):
        if span > signed.shape[1]:
            continue
        width = signed.shape[1] + 1 - span
        travel = signed[:, :width].copy()
        flip = np.ones_like(travel)
        for k in range(1, span):
            flip *= sign[:, k - 1 : k - 1 + width]
            travel += flip * signed[:, k : k + width]
        # A second, spatially distinct traverse must see the jump in the same direction.
        witness = np.zeros_like(travel)
        for shift in (1, 2):
            alignment = np.einsum("ijk,ijk->ij", a[:-shift, :width], a[shift:, :width])
            agree = alignment * travel[:-shift] * travel[shift:] > 0
            for source, target in (
                (slice(shift, None), slice(None, -shift)),
                (slice(None, -shift), slice(shift, None)),
            ):
                np.maximum(
                    witness[target],
                    np.where(agree, abs(travel[source]), 0),
                    out=witness[target],
                )
        score = np.fmin(np.nan_to_num(abs(travel), nan=0), witness / 0.7)
        # Cut the largest single traverse, not innocent edges either side of a slip.
        i, j = np.nonzero(score > 0)
        largest = np.argmax(
            np.stack([abs(signed[i, j + k]) for k in range(span)]), axis=0
        )
        np.maximum.at(best, (i, j + largest), score[i, j])
    return best


def confidence(points, normals):
    """Horizontal (H,W-1) and vertical (H-1,W) edge maps, never crossing holes."""
    if points.shape != normals.shape or points.ndim != 3 or points.shape[-1] != 3:
        raise ValueError("need matching H x W x 3 point and normal grids")

    def tiled(p, n):
        result = np.empty((len(p), p.shape[1] - 1), "f4")
        for start in range(0, len(p), 128):
            lo, hi = max(start - 2, 0), min(start + 130, len(p))
            result[start : start + 128] = along_rows(p[lo:hi], n[lo:hi])[
                start - lo : start - lo + 128
            ]
        return result

    return tiled(points, normals), tiled(
        points.swapaxes(0, 1), normals.swapaxes(0, 1)
    ).T


def alarms(points, maps, threshold):
    """One review marker per 80-voxel neighbourhood. Cuts themselves are not suppressed."""
    midpoints, values = [], []
    for score, di, dj in zip(maps, (0, 1), (1, 0)):
        i, j = np.nonzero(score >= threshold)
        midpoints.append((points[i, j] + points[i + di, j + dj]) / 2)
        values.append(score[i, j])
    order = np.argsort(-np.concatenate(values), kind="stable")
    xyz = np.vstack(midpoints)[order]
    tree = cKDTree(xyz)
    taken = np.zeros(len(xyz), bool)
    chosen = []
    for i, p in enumerate(xyz):
        if not taken[i]:
            chosen.append(i)
            taken[tree.query_ball_point(p, 80)] = True
    return xyz[chosen]


def pieces(valid, cuts):
    """Maximal contiguous strips of two or more points without a marked edge."""
    if len(cuts) + 1 != len(valid):
        raise ValueError("expected N-1 edge cuts")
    together = valid[1:] & valid[:-1] & ~cuts
    edges = np.flatnonzero(np.diff(np.r_[False, together, False]))
    return [slice(i, j + 1) for i, j in edges.reshape(-1, 2)]
