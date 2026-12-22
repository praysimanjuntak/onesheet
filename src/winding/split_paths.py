"""Split a 20-voxel-pitch mesh into candidate VC3D strips. Never move a point."""

import argparse
import json
from pathlib import Path

import numpy as np

from slip import alarms, confidence, pieces
from strokes import collections


def export(points, axes, dest, threshold):
    if points.ndim != 3 or points.shape[-1] != 3 or axes.shape != points.shape:
        raise ValueError("expected matching H x W x 3 XYZ points and normals")
    valid = np.isfinite(points).all(-1) & (points > 0).all(-1)
    norm = np.linalg.norm(axes, axis=-1)
    valid &= np.isfinite(norm) & (norm > 0)
    if not valid.any():
        raise ValueError("no vertices with both geometry and independent normals")
    unit = np.full(axes.shape, np.nan, "f4")
    unit[valid] = axes[valid] / norm[valid, None]
    emit(points, valid, confidence(points, unit), dest, threshold)


def emit(points, valid, maps, dest, threshold):
    proposals = []
    for key, grid, keep, scores in [
        ("r", points, valid, maps[0]),
        ("c", points.swapaxes(0, 1), valid.T, maps[1].T),
    ]:
        for i in range(len(grid)):
            for span in pieces(keep[i], scores[i] >= threshold):
                proposals.append((f"{key}{i}-{span.start}", grid[i, span]))
    dest.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        dest / "slips.npz",
        valid=valid,
        row_score=maps[0],
        column_score=maps[1],
        markers_xyz=alarms(points, maps, threshold),
        threshold=threshold,
    )
    # Large patches contain over a million emitted points. Stream one strip at a time.
    with (dest / "onesheet_strips.json").open("x") as stream:
        stream.write('{"vc_pointcollections_json_version":"1","collections":{')
        for key, strip in collections(proposals):
            if key != "1":
                stream.write(",")
            stream.write(f'"{key}":')
            stream.write(json.dumps(strip, separators=(",", ":"), allow_nan=False))
        stream.write("}}\n")
    print(
        f"{len(proposals)} strips; {sum(np.count_nonzero(a >= threshold) for a in maps)} cuts"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "source",
        type=Path,
        help="NPZ: xyz and independent normal_xyz arrays in H×W×3 order, 9.6 µm voxels",
    )
    cli.add_argument(
        "dest",
        type=Path,
        help="new directory for scores, review markers and VC3D strips",
    )
    cli.add_argument(
        "--threshold", type=float, default=19, choices=[8, 10, 12, 16, 19, 20]
    )
    args = cli.parse_args()
    with np.load(args.source) as data:
        export(data["xyz"], data["normal_xyz"], args.dest, args.threshold)
