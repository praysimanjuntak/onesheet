"""Two nearly identical PHerc0139 meshes part at one border. Which one leaves its sheet?

A mesh that stays on its sheet does not travel along the sheet normals. This follows both
meshes across the border and adds up that travel. It uses the same Lasagna normals as the
checker, so it is not independent of them, and nobody has looked at the CT there.
"""

import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from planted import PLAN, winding
from slip import outward
from slip_field import decode, field
from slip_pair import height
from sources import digest

STEPS = (6, 10, 14)  # grid steps followed on each side of the border
NEAR = 300  # level-2 voxels: normals are fetched only this close to the border
OUT = Path("results/w045-climb.json")


def changed_area(copy, control, spec):
    """Vertices of the copy that sit about one sheet away from the control."""
    label, count = ndi.label(abs(height(copy, control)) >= spec["changed_voxels"])
    size = np.bincount(label.ravel(), minlength=count + 1)
    size[0] = 0
    return size[label] >= spec["changed_vertices"]


def border_points(points, away):
    """Midpoints of the grid edges where the changed area starts."""
    valid = np.isfinite(points).all(2)
    across = (away[:, :-1] != away[:, 1:]) & valid[:, :-1] & valid[:, 1:]
    down = (away[:-1] != away[1:]) & valid[:-1] & valid[1:]
    return (
        np.vstack(
            [
                (points[:, :-1] + points[:, 1:])[across],
                (points[:-1] + points[1:])[down],
            ]
        )
        / 2
    )


def normals_near(meshes, border):
    """Lasagna normals near the border, turned to the side each mesh faces."""
    tree, close = cKDTree(border), {}
    for name, points in meshes.items():
        far = np.ones(points.shape[:2], bool)
        here = np.isfinite(points).all(2)
        far[here] = tree.query(points[here])[0] > NEAR
        close[name] = np.where(far[..., None], np.nan, points)
    raw, start, out = field(close, scan="PHerc0139"), 0, {}
    for name, points in close.items():
        known = np.isfinite(points).all(2)
        stop = start + np.count_nonzero(known)
        normals = np.full(points.shape, np.nan)
        normals[known] = decode(raw[start:stop])
        out[name] = outward(meshes[name], normals)
        start = stop
    return out


def crossings(away, steps):
    """Straight grid paths from the shared part into the changed area."""
    paths = []
    for flip in (False, True):
        grid = away.T if flip else away
        for i, j in np.argwhere(grid[:, :-1] != grid[:, 1:]):
            line = np.arange(j - steps + 1, j + steps + 1)
            if line[0] < 0 or line[-1] >= grid.shape[1]:
                continue
            side = grid[i, line]
            if (side[:steps] != side[0]).any() or (side[steps:] != side[-1]).any():
                continue
            line = line[::-1] if side[0] else line
            other = np.full(len(line), i)
            paths.append((line, other) if flip else (other, line))
    return np.array(paths)


def climb(points, normals, paths):
    """How far each path travels along the sheet normals, in level-2 voxels."""
    p, n = (grid[paths[:, 0], paths[:, 1]] for grid in (points, normals))
    return ((n[:, 1:] + n[:, :-1]) / 2 * np.diff(p, axis=1)).sum((1, 2))


def main():
    spec = json.loads(PLAN.read_text())["natural"]
    meshes = {
        k: winding("PHerc0139", spec["scan"], spec[k]) for k in ("slipped", "control")
    }
    rows, cols = np.min([m.shape[:2] for m in meshes.values()], axis=0)
    meshes = {k: m[:rows, :cols] for k, m in meshes.items()}
    copy, control = meshes["slipped"], meshes["control"]
    away = changed_area(copy, control, spec)
    border = border_points(copy, away)
    normals = normals_near(meshes, border)
    apart = np.linalg.norm(copy - control, axis=2)
    result = {
        "protocol_sha256": digest(PLAN),
        "slipped": spec["slipped"],
        "control": spec["control"],
        "border_points": len(border),
        "height_between_them_voxels": round(
            float(np.nanmedian(height(copy, control)[away])), 2
        ),
        # The same row and column must be the same place on both meshes.
        "same_vertex_apart_voxels": round(float(np.nanmedian(apart[~away])), 2),
        "steps_each_side": {},
    }
    for steps in STEPS:
        paths = crossings(away, steps)
        travel = {k: climb(meshes[k], normals[k], paths) for k in meshes}
        both = np.isfinite(travel["slipped"]) & np.isfinite(travel["control"])
        travel = {k: v[both] for k, v in travel.items()}
        result["steps_each_side"][steps] = {
            "crossings": len(paths),
            "measured": int(both.sum()),
            "climb_voxels_25_50_75": {
                k: np.percentile(v, [25, 50, 75]).round(1).tolist()
                for k, v in travel.items()
            },
            "climbs_over_6_voxels": {
                k: round(float((abs(v) > 6).mean()), 3) for k, v in travel.items()
            },
            "control_climbs_more": round(
                float((abs(travel["control"]) > abs(travel["slipped"])).mean()), 3
            ),
        }
    print(json.dumps(result, indent=1))
    OUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
