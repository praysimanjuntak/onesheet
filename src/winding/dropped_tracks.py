"""Of the track points a radius of 16 voxels drops, how many have no checked patch on their own sheet?

Runs beside windcon (github.com/praysimanjuntak/windcon) on a PHercParis4 spiral dataset with `tracks` and
`verified_patches`. Counts 400,000 random track points of a slice range.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

RADIUS, SHEET = (
    16.0,
    4.0,
)  # Villa's default; a patch this close along its normal covers the sheet


def main(windcon, dataset, z0, z1, count=400_000):
    sys.path.insert(0, str(windcon / "experiments/spiral_fit"))
    from patch_surfaces import patch_vertices

    found = [
        patch_vertices(d, z0, z1)
        for d in sorted((dataset / "verified_patches").iterdir())
    ]
    vertices, normals = (
        np.concatenate([f[i] for f in found if f is not None]).astype("f4")
        for i in (0, 1)
    )
    store = next((dataset / "tracks").glob("*.vctracks"))
    points = np.memmap(store / "coordinates.i32", mode="r", dtype="<i4").reshape(-1, 3)
    rng, parts, have = np.random.default_rng(0), [], 0
    while have < count:
        at = int(rng.integers(0, len(points) - 2000))
        p = np.asarray(points[at : at + 2000])
        p = p[(p[:, 0] >= z0) & (p[:, 0] < z1)]
        parts.append(p[rng.permutation(len(p))[:200]])
        have += len(parts[-1])
    xyz = np.concatenate(parts)[:, ::-1].astype("f4")  # stored z, y, x
    distance, index = cKDTree(vertices).query(
        xyz, k=48, distance_upper_bound=RADIUS, workers=2
    )
    near = np.isfinite(distance)
    index = np.where(near, index, 0)
    along = np.abs(((xyz[:, None] - vertices[index]) * normals[index]).sum(-1))
    dropped = near[:, 0]
    covered = (near & (along <= SHEET)).any(1)
    return {
        "z": [z0, z1],
        "track_points": len(xyz),
        "dropped": float(dropped.mean()),
        "dropped_without_a_patch_on_their_sheet": float(
            (dropped & ~covered).sum() / dropped.sum()
        ),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("windcon", type=Path)
    cli.add_argument("dataset", type=Path)
    cli.add_argument("z", type=int, nargs=2)
    a = cli.parse_args()
    print(json.dumps(main(a.windcon, a.dataset, *a.z), indent=1))
