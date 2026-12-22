"""Cut sheet changes corroborated along parallel paths. Input points/normals in XYZ."""

import numpy as np
from scipy.ndimage import uniform_filter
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


def facing(points):
    """The mesh's own normal at every vertex, not normalised."""
    return np.cross(np.gradient(points, axis=0), np.gradient(points, axis=1))


def outward(points, normals):
    """Turn each normal to the side its own mesh faces, so travel keeps one sign."""
    sign = np.sign(np.einsum("ijk,ijk->ij", facing(points), normals))
    return normals * np.where(sign == 0, 1, sign)[..., None]


def trusted(points, normals):
    """Vertices where the supplied normals can be believed.

    A sheet switch bends the mesh for a few vertices. Where over a quarter of the 15 x 15
    vertices around one lean more than 14 degrees from the mesh, the normals are wrong, and
    a steady lean adds up like a jump.
    """
    own = facing(points)
    length = np.linalg.norm(own, axis=2)
    cosine = abs(np.einsum("ijk,ijk->ij", own, normals)) / np.where(length, length, 1)
    known = np.isfinite(cosine)
    lean, near = (
        uniform_filter(m.astype("f4"), 15, mode="constant")
        for m in (known & (cosine < 0.97), known)
    )
    return known & (lean <= 0.25 * near)


def between(maps, vertices):
    """Edge maps silenced wherever either end is not one of these vertices."""
    rows = vertices[:, :-1] & vertices[:, 1:]
    return np.where(rows, maps[0], 0), np.where(
        vertices[:-1] & vertices[1:], maps[1], 0
    )


def stays(travel):
    """Mean height of the three vertices after each edge minus the three before it.

    `travel` is the height gained along every edge of a row; NaN marks a hole, and
    the result is NaN wherever the six vertices touch one.
    """
    hole = ~np.isfinite(travel)
    start = ((0, 0), (1, 0))
    height = np.pad(np.where(hole, 0, travel).cumsum(1), start)
    holes = np.pad(hole.cumsum(1), start)
    total = np.pad(height.cumsum(1), start)
    result = np.full(travel.shape, np.nan)
    j = np.arange(2, height.shape[1] - 3)
    step = (total[:, j + 4] - 2 * total[:, j + 1] + total[:, j - 2]) / 3
    result[:, j] = np.where(holes[:, j + 3] == holes[:, j - 2], step, np.nan)
    return result


def climb(points, normals):
    """Height gained across the sheet along every edge of a row."""
    return np.einsum(
        "ijk,ijk->ij", np.diff(points, axis=1), (normals[:, :-1] + normals[:, 1:]) / 2
    )


def kept_along_rows(points, normals, density):
    """Size of the jumps that stay, times sqrt(13 x sheets per voxel)."""
    sheets = np.maximum((density[:, :-1] + density[:, 1:]) / 2, 0)
    size = abs(stays(climb(points, normals))) * np.sqrt(13 * sheets)
    return np.nan_to_num(size, nan=0).astype("f4")


def kept_steps(points, normals, density):
    """Edge maps of jumps that stay, in voxels scaled to a 13-voxel sheet spacing.

    Six vertices in a row must be free of holes. The same jump counts for more where
    sheets are packed closer; density is sheets per voxel, NaN where unknown.
    """
    normals = outward(points, normals)
    return kept_along_rows(points, normals, density), kept_along_rows(
        points.swapaxes(0, 1), normals.swapaxes(0, 1), density.T
    ).T


def either(kept, spikes):
    """One score from both detectors: 1 is the published cutoff of the surer one.

    v0.15's review cutoff for jumps that stay, v0.11's for coherent spikes.
    """
    return tuple(np.maximum(a / 11.9, b / 19) for a, b in zip(kept, spikes))


def alarms(points, maps, threshold):
    """One review marker per 80-voxel neighbourhood. Cuts themselves are not suppressed."""
    return ranked(points, maps, threshold)[0]


def ranked(points, maps, threshold):
    """The same markers, strongest first, with their scores and (axis, row, column) edges.

    Axis 0 joins (row, column) to the next column, axis 1 to the next row.
    """
    found = [np.argwhere(score >= threshold) for score in maps]
    values = np.concatenate([score[tuple(e.T)] for score, e in zip(maps, found)])
    order = np.argsort(-values, kind="stable")
    axis = np.repeat([0, 1], [len(e) for e in found])[order]
    i, j = np.vstack(found)[order].T
    xyz = (points[i, j] + points[i + axis, j + 1 - axis]) / 2
    tree = cKDTree(xyz)
    taken = np.zeros(len(xyz), bool)
    chosen = []
    for k, p in enumerate(xyz):
        if not taken[k]:
            chosen.append(k)
            taken[tree.query_ball_point(p, 80)] = True
    return xyz[chosen], values[order][chosen], np.column_stack((axis, i, j))[chosen]


def pieces(valid, cuts):
    """Maximal contiguous strips of two or more points without a marked edge."""
    if len(cuts) + 1 != len(valid):
        raise ValueError("expected N-1 edge cuts")
    together = valid[1:] & valid[:-1] & ~cuts
    edges = np.flatnonzero(np.diff(np.r_[False, together, False]))
    return [slice(i, j + 1) for i, j in edges.reshape(-1, 2)]
