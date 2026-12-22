"""Additional negative control. All alarms on the three reviewed bands count against us."""

import hashlib
import json
from pathlib import Path

import numpy as np

from bridge import HOME
from bridge import PLAN as BRIDGE
from slip import alarms, confidence
from slip_field import decode, field
from sources import fetch_mesh, mesh
from strokes import PLAN


def load():
    """The three reviewed bands as point grids, with their published areas."""
    grids, areas = {}, {}
    url = json.loads(BRIDGE.read_text())["source"] + PLAN["reference"]
    for band in PLAN["bands"]:
        folder = HOME / PLAN["reference"] / band
        fetch_mesh(url + band + "/", folder)
        area = json.loads((folder / "meta.json").read_text())["area_cm2"]
        points = mesh(folder).astype("f8")
        points[~(points > 0).all(2)] = np.nan
        grids[band] = points
        areas[band] = area
    return grids, areas


def main():
    grids, areas = load()
    raw = field(grids)
    offset = 0
    result = {"normal_sha256": hashlib.sha256(raw).hexdigest(), "bands": {}}
    for band, points in grids.items():
        valid = np.isfinite(points).all(2)
        normals = np.full(points.shape, np.nan, "f4")
        stop = offset + int(valid.sum())
        normals[valid] = decode(raw[offset:stop])
        offset = stop
        scores = confidence(points, normals)
        n = len(alarms(points, scores, 19))
        result["bands"][band] = {
            "area_cm2": areas[band],
            "alerts": n,
            "vertices": int(valid.sum()),
            "with_normals": int(np.isfinite(normals[:, :, 0]).sum()),
            "projected_fa_per_100mm": 2 * n / areas[band],
        }
    result["area_cm2"] = sum(areas.values())
    result["alerts"] = sum(q["alerts"] for q in result["bands"].values())
    result["projected_fa_per_100mm"] = 2 * result["alerts"] / result["area_cm2"]
    Path("results/slip-bands.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
