"""Do pieces of unchecked traces stay on one sheet, judged by a fit that never saw them?

Two measures: `rounded` gives every point the fit's nearest sheet (eleventh amendment of fit_protocol.json), `apart`
counts pairs more than half a winding apart (plans/judge-second.md). `health` sorts the uncut traces by the share the
cutter keeps (plans/trace-health.md). Runs on the CPU like fit_views.py. `folder` holds the arms of fit_window.py: raw,
tiles and clean, each a folder of tifxyz patches in level 2 voxels.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage

import health
from fit_views import TURN, Fit
from pieces import quad_mask

ARMS, PAIRS = ("raw", "tiles", "clean"), 400


def read(folder, z0, z1):
    grid = np.stack([tifffile.imread(folder / f"{c}.tif") for c in "zyx"], -1)
    inside = (grid > 0).all(-1) & (grid[..., 0] >= z0) & (grid[..., 0] < z1)
    return grid.astype("f4"), quad_mask(inside.astype(np.int32))


def windings(fit, grid, quads):
    """The fit's winding number under every quad centre, followed around the scroll without its step."""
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
    return out[quads]


def judge(fit, folder, rng):
    """Name, weight, both shares of wrong pairs and size of every patch with at least 20 quads in the window."""
    rows = []
    for patch in sorted(folder.iterdir()):
        if not (patch / "x.tif").exists():
            continue
        grid, quads = read(patch, *fit.z)
        if quads.sum() < 20:
            continue
        number = windings(fit, grid, quads)
        _, share = np.unique(np.round(number), return_counts=True)
        share = share / share.sum()
        a, b = number[rng.integers(len(number), size=(2, PAIRS))]
        size = int(quads.sum())
        rows.append(
            (
                patch.name,
                np.sqrt(size),
                1 - share @ share,
                (np.abs(a - b) > 0.5).mean(),
                size,
            )
        )
    print(folder.name, len(rows), "patches", flush=True)
    return rows


def main(villa, checkpoint, umbilicus, folder, out, checked=None):
    fit, rng = Fit(villa, checkpoint, umbilicus), np.random.default_rng(2212)
    rows = {arm: judge(fit, folder / arm, rng) for arm in ARMS}

    def lineage(name):
        return name.split("-piece_")[0].split("_region_")[0]

    kept = {}
    for name, *_, size in rows["clean"]:
        trace = name.split("-piece_")[0]
        kept[trace] = kept.get(trace, 0) + size
    names, weight, _, apart, size = map(np.array, zip(*rows["raw"]))
    share = np.array([kept.get(n.split("-piece_")[0], 0) for n in names]) / size
    groups = sorted({lineage(r[0]) for v in rows.values() for r in v})
    index = {g: i for i, g in enumerate(groups)}
    pick = np.random.default_rng(2212).integers(len(groups), size=(4000, len(groups)))
    result = {
        "traces": len(groups),
        "arms": {},
        "health": health.report(share, size, weight, apart, list(map(lineage, names))),
    }
    for arm, v in rows.items():
        result["arms"][arm] = {"patches": len(v), "quads": sum(r[4] for r in v)}
    for column, measure in ((2, "rounded"), (3, "apart")):
        share = {}
        report = result[measure] = {}
        for arm, v in rows.items():
            weight, wrong = (np.array([r[k] for r in v]) for k in (1, column))
            at = np.array([index[lineage(r[0])] for r in v])
            top, bottom = (
                np.bincount(at, x, len(groups))[pick].sum(1)
                for x in (weight * wrong, weight)
            )
            share[arm] = top / bottom
            report[arm] = {
                "wrong_pairs": float(np.average(wrong, weights=weight)),
                "interval_95": np.percentile(share[arm], [2.5, 97.5]).tolist(),
            }
        for arm in ("raw", "tiles"):
            report["clean"][f"minus {arm}, 95% interval"] = np.percentile(
                share["clean"] - share[arm], [2.5, 97.5]
            ).tolist()
        clean = report["clean"]
        report["passed"] = bool(
            clean["wrong_pairs"] <= report["raw"]["wrong_pairs"] / 2
            and clean["minus raw, 95% interval"][1] < 0
            and clean["minus tiles, 95% interval"][1] < 0
        )
    if checked:
        v = judge(fit, checked, rng)
        for column, measure in ((2, "rounded"), (3, "apart")):
            result[measure]["checked, which trained this fit"] = float(
                np.average([r[column] for r in v], weights=[r[1] for r in v])
            )
    print(json.dumps(result, indent=1))
    out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("villa", "checkpoint", "umbilicus", "folder", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--checked", type=Path, help="folder of patches people checked")
    main(**vars(cli.parse_args()))
