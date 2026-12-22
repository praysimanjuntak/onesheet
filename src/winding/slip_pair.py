"""A curated PHerc0139 mesh copies its neighbour except for one area on the next sheet. Is it marked?"""

import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from planted import MM, PLAN, judge, unit, winding
from slip import facing
from slip_field import lasagna
from sources import digest


def height(points, other):
    """Distance of each vertex from the other surface, along that surface's normal."""
    normals = unit(other)
    known = np.isfinite(normals).all(2)
    out = np.full(points.shape[:2], np.nan)
    here = np.isfinite(points).all(2)
    gap, k = cKDTree(other[known]).query(points[here], distance_upper_bound=60)
    near = np.isfinite(gap)
    q, m = other[known][k[near]], normals[known][k[near]]
    value = np.full(len(gap), np.nan)
    value[near] = ((points[here][near] - q) * m).sum(1)
    out[here] = value
    return out


def main():
    spec = json.loads(PLAN.read_text())["natural"]
    copy, control = (
        winding("PHerc0139", spec["scan"], spec[k]) for k in ("slipped", "control")
    )
    away = abs(height(copy, control)) >= spec["changed_voxels"]
    label, count = ndi.label(away)
    size = np.bincount(label.ravel(), minlength=count + 1)
    size[0] = 0
    away = size[label] >= spec["changed_vertices"]
    valid = np.isfinite(copy).all(2)
    border = np.vstack(
        [
            (copy[:, :-1] + copy[:, 1:])[
                (away[:, :-1] != away[:, 1:]) & valid[:, :-1] & valid[:, 1:]
            ],
            (copy[:-1] + copy[1:])[(away[:-1] != away[1:]) & valid[:-1] & valid[1:]],
        ]
    )
    border /= 2
    result = {
        "protocol_sha256": digest(PLAN),
        "areas_on_another_sheet": int((size >= spec["changed_vertices"]).sum()),
        "border_points": len(border),
        "median_height_voxels": round(
            float(np.nanmedian(abs(height(copy, control))[away])), 2
        ),
    }
    for name, points, normals, density in lasagna(
        {"slipped": copy, "control": control}, "PHerc0139"
    ):
        marks, judged = judge(points, normals, density)
        area = np.nansum(np.linalg.norm(facing(points), axis=2)) * 9.6e-4**2
        row = result[name] = {
            "area_cm2": round(float(area), 1),
            "judged_share_of_grid": round(judged, 4),
        }
        for tool, xyz in marks.items():
            far = np.ones(len(xyz), bool)
            covered = 0.0
            if len(xyz) and len(border):
                covered = float((cKDTree(xyz).query(border)[0] <= MM).mean())
                far = cKDTree(border).query(xyz)[0] > MM
            row[tool] = {
                "markers": len(xyz),
                "border_within_1_mm_of_a_marker": round(covered, 4),
                "markers_elsewhere_per_cm2": round(float(far.sum() / area), 3),
            }
    print(json.dumps(result, indent=1))
    Path("results/slip-pair.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
