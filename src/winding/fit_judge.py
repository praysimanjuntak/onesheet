"""Do pieces of unchecked traces stay on one sheet, judged by a fit that never saw them?

Rules in fit_protocol.json, eleventh amendment. Runs on the CPU like fit_views.py. `folder` holds the arms of
fit_window.py: raw, clean and tiles, each a folder of tifxyz patches in level 2 voxels.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage

from fit_views import TURN, Fit
from pieces import quad_mask

ARMS = ("raw", "tiles", "clean")


def read(folder, z0, z1):
    grid = np.stack([tifffile.imread(folder / f"{c}.tif") for c in "zyx"], -1)
    inside = (grid > 0).all(-1) & (grid[..., 0] >= z0) & (grid[..., 0] < z1)
    return grid.astype("f4"), quad_mask(inside.astype(np.int32))


def sheets(fit, grid, quads):
    """The fit's sheet under every quad centre, followed around the scroll without its step."""
    corners = [grid[:-1, :-1], grid[1:, :-1], grid[:-1, 1:], grid[1:, 1:]]
    number, angle = fit.winding((sum(corners) / 4)[quads])
    full = np.zeros(quads.shape)
    full[quads] = angle
    out = np.full(quads.shape, np.nan)
    parts, count = ndimage.label(quads)
    out[quads] = number
    for i in range(1, count + 1):
        part = parts == i
        rows = np.flatnonzero(part.any(1))
        columns = np.flatnonzero(part.any(0))
        box = np.ix_(
            np.arange(rows[0], rows[-1] + 1), np.arange(columns[0], columns[-1] + 1)
        )
        near = ndimage.distance_transform_edt(
            ~part[box], return_distances=False, return_indices=True
        )
        turned = np.unwrap(full[box][tuple(near)], axis=1)
        middle = turned[:, turned.shape[1] // 2]
        turned -= (np.round((middle - np.unwrap(middle)) / TURN) * TURN)[:, None]
        turns = np.round((turned - full[box]) / TURN)
        out[box] = np.where(part[box], out[box] - turns, out[box])
    return np.round(out[quads])


def main(villa, checkpoint, umbilicus, folder, out):
    fit = Fit(villa, checkpoint, umbilicus)
    rows = {a: [] for a in ARMS}
    for arm in ARMS:
        for patch in sorted((folder / arm).iterdir()):
            if not (patch / "x.tif").exists():
                continue
            grid, quads = read(patch, *fit.z)
            if quads.sum() < 20:
                continue
            _, share = np.unique(sheets(fit, grid, quads), return_counts=True)
            share = share / share.sum()
            rows[arm].append(
                (patch.name, np.sqrt(quads.sum()), 1 - share @ share, int(quads.sum()))
            )
        print(arm, len(rows[arm]), "patches", flush=True)

    def lineage(name):
        return name.split("-piece_")[0].split("_region_")[0]

    groups = sorted({lineage(r[0]) for v in rows.values() for r in v})
    index = {g: i for i, g in enumerate(groups)}
    pick = np.random.default_rng(2212).integers(len(groups), size=(4000, len(groups)))
    result, share = {}, {}
    for arm, v in rows.items():
        names, weight, wrong, size = zip(*v)
        weight, wrong, size = map(np.array, (weight, wrong, size))
        total = np.zeros((len(groups), 2))
        np.add.at(
            total,
            [index[lineage(n)] for n in names],
            np.column_stack((weight * wrong, weight)),
        )
        top, bottom = total[pick].sum(1).T
        share[arm] = top / np.maximum(bottom, 1e-9)
        result[arm] = {
            "patches": len(v),
            "quads": int(size.sum()),
            "wrong_pairs_drawn": float(weight @ wrong / weight.sum()),
            "interval_95": np.percentile(share[arm], [2.5, 97.5]).tolist(),
            "typical_piece_side_quads": float(np.sqrt(weight @ size / weight.sum())),
        }
    for arm in ("raw", "tiles"):
        result["clean"][f"minus {arm}, 95% interval"] = np.percentile(
            share["clean"] - share[arm], [2.5, 97.5]
        ).tolist()
    clean, raw = result["clean"], result["raw"]
    result["passed"] = bool(
        clean["wrong_pairs_drawn"] <= raw["wrong_pairs_drawn"] / 2
        and clean["minus raw, 95% interval"][1] < 0
        and clean["minus tiles, 95% interval"][1] < 0
    )
    result["traces"] = len(groups)
    print(json.dumps(result, indent=1))
    out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("villa", "checkpoint", "umbilicus", "folder", "out"):
        cli.add_argument(name, type=Path)
    a = cli.parse_args()
    main(a.villa, a.checkpoint, a.umbilicus, a.folder, a.out)
