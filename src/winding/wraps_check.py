"""Do pieces of the published PHerc0139 wraps stay on one sheet, judged by AndreasHad's unrolling into 108 turns?

Rules in wraps_protocol.json. `turns` is his release (PHerc0139_t001 ...), `wraps` the meshes as published, `cut` the
output folder of clean_mesh.py for each of them, all in the voxels of scan 20250728140407.
"""

import argparse
import json
from pathlib import Path

import imagecodecs
import numpy as np
import tifffile
from scipy import ndimage
from scipy.spatial import cKDTree

NEAR, SEAM, CIRCLE = 5.0, 4.3 / 360, 2 * np.pi
STEPS = np.arange(-4, 5) / 4  # quarter nodes around the nearest one


def read(folder):
    grid = np.stack([tifffile.imread(folder / f"{c}.tif") for c in "zyx"], -1)
    return grid.astype("f4"), (grid > 0).all(-1)


class Axis:
    """The middle of an inner turn, by slice."""

    def __init__(self, folder):
        grid, ok = read(folder)
        points = grid[ok]
        part = (points[:, 0] // 200).astype(int)
        self.at = np.array([points[part == i].mean(0) for i in np.unique(part)])

    def angle(self, zyx):
        y, x = (
            zyx[:, i] - np.interp(zyx[:, 0], self.at[:, 0], self.at[:, i])
            for i in (1, 2)
        )
        return np.arctan2(y, x)


def closest(grid, ok, tree, nodes, points, best):
    """Distance to one turn, bilinear between its nodes, where it can beat `best`. And the nearest node's index."""
    reach, k = tree.query(points, distance_upper_bound=20)
    todo = np.flatnonzero(np.isfinite(reach) & (reach < best + 12))
    out = np.full(len(points), np.inf)
    if not len(todo):
        return out, k
    points, node = points[todo], nodes[k[todo]]
    near = reach[todo].copy()
    for du in STEPS:
        for dv in STEPS:
            r, c = node[:, 0] + du, node[:, 1] + dv
            i = np.floor(r).astype(int).clip(0, ok.shape[0] - 2)
            j = np.floor(c).astype(int).clip(0, ok.shape[1] - 2)
            f, g = (r - i)[:, None], (c - j)[:, None]
            whole = ok[i, j] & ok[i + 1, j] & ok[i, j + 1] & ok[i + 1, j + 1]
            whole &= ((f >= 0) & (f <= 1) & (g >= 0) & (g <= 1))[:, 0]
            on = (grid[i, j] * (1 - f) + grid[i + 1, j] * f) * (1 - g) + (
                grid[i, j + 1] * (1 - f) + grid[i + 1, j + 1] * f
            ) * g
            near = np.where(
                whole, np.minimum(near, np.linalg.norm(on - points, axis=1)), near
            )
    out[todo] = near
    return out, k


def unwrapped(angle, ok):
    """The angle over the mesh without its step, whole turns settled row by row."""
    nearest = ndimage.distance_transform_edt(
        ~ok, return_distances=False, return_indices=True
    )
    full = np.unwrap(angle[tuple(nearest)], axis=1)
    middle = full[:, full.shape[1] // 2]
    return full - (np.round((middle - np.unwrap(middle)) / CIRCLE) * CIRCLE)[:, None]


def numbers(turns, meshes, second=None, doubtful=None):
    """Per mesh the sheet number of every vertex, NaN where the turns do not say or are marked as doubtful."""
    folders = sorted(turns.glob("PHerc0139_t[0-9]*"))
    axis = Axis(folders[4])
    if second:  # smaller pieces that carry the number of a turn as well
        folders += sorted(p.parent for p in second.rglob("meta.json"))
    held = {}
    for name, folder in meshes.items():
        grid, ok = read(folder)
        n = ok.sum()
        held[name] = grid[ok], ok, np.full(n, np.inf), np.zeros(n), np.zeros(n, bool)
    for folder in folders:
        turn = json.loads((folder / "meta.json").read_text())["turn"]
        grid, ok = read(folder)
        nodes = np.argwhere(ok)
        low, high = grid[ok].min(0) - 20, grid[ok].max(0) + 20
        tree = cKDTree(grid[ok])
        unsure = np.zeros(len(nodes), bool)
        # His masks have the grid of the turn, 255 where it may sit on the wrong sheet.
        if doubtful and (mask := doubtful / f"{folder.name}.png").exists():
            unsure = imagecodecs.png_decode(mask.read_bytes())[ok] == 255
        for points, _, best, which, skip in held.values():
            here = np.flatnonzero(((points > low) & (points < high)).all(1))
            if len(here):
                d, k = closest(grid, ok, tree, nodes, points[here], best[here])
                win = d < best[here]
                best[here[win]], which[here[win]] = d[win], turn
                skip[here[win]] = unsure[k[win]]
        print("turn", turn, flush=True)
    out = {}
    for name, (points, ok, best, which, skip) in held.items():
        angle = axis.angle(points)
        # Every turn starts on the line straight along +y and runs inward with the angle.
        since = np.mod(angle - np.pi / 2, CIRCLE) / CIRCLE
        full = np.full(ok.shape, np.nan)
        full[ok] = angle
        value = which - since + unwrapped(full, ok)[ok] / CIRCLE
        good = (best <= NEAR) & (since > SEAM) & (since < 1 - SEAM) & ~skip
        offset = np.angle(np.exp(1j * CIRCLE * value[good]).mean()) / CIRCLE
        sheet = np.full(ok.shape, np.nan)
        sheet[ok] = np.where(good, np.round(value - offset), np.nan)
        out[name] = sheet, ok
    return out


def wrong_pairs(sheet, pieces):
    """Weight and chance that two counted vertices of a piece carry different numbers."""
    weight = wrong = 0.0
    seen = np.isfinite(sheet)
    for piece in np.unique(pieces[pieces >= 0]):
        _, count = np.unique(sheet[(pieces == piece) & seen], return_counts=True)
        n = count.sum()
        if n > 1:
            weight, wrong = (
                weight + n,
                wrong + n * (1 - (count * (count - 1)).sum() / (n * (n - 1))),
            )
    return weight, wrong


def pieces_of(folder, shape):
    out = np.full(shape, -1)
    for i, piece in enumerate(sorted(folder.glob("*/piece_*"))):
        row, col = json.loads((piece / "meta.json").read_text())["onesheet_origin_rc"]
        x = tifffile.imread(piece / "x.tif")
        view = out[row : row + x.shape[0], col : col + x.shape[1]]
        view[x > 0] = i
    return out


def main(turns, wraps, cut, out, maps, second=None, doubtful=None):
    meshes = {d.name: d for d in sorted(wraps.iterdir()) if (cut / d.name).is_dir()}
    rows, total, kept = {}, {}, {}
    for name, (sheet, ok) in numbers(turns, meshes, second, doubtful).items():
        r, c = np.indices(ok.shape) // 32
        own = pieces_of(cut / name, ok.shape)
        ways = {
            "as published": np.where(ok, 0, -1),
            "cut every 32": np.where(ok, r * 1000 + c, -1),
            "OneSheet": own,
        }
        row = {"numbered": float(np.isfinite(sheet).sum() / ok.sum())}
        for way, pieces in ways.items():
            weight, wrong = wrong_pairs(sheet, pieces)
            row[way] = wrong / weight if weight else None
            a, b = total.get(way, (0, 0))
            total[way] = a + weight, b + wrong
        row["area kept"] = float((own >= 0).sum() / ok.sum())
        row["largest piece"] = float(np.bincount(own[own >= 0]).max() / ok.sum())
        kept[name] = (own >= 0).sum(), ok.sum()
        rows[name] = row
        if maps:
            np.savez_compressed(maps / f"{name}.npz", sheet=sheet, pieces=own, ok=ok)
        print(name, {k: round(v, 3) for k, v in row.items() if v is not None})
    a, b = np.sum(list(kept.values()), axis=0)
    result = {
        "wrong pairs, pooled": {k: v[1] / v[0] for k, v in total.items()},
        "area kept, pooled": float(a / b),
        "wraps": rows,
    }
    print({k: v for k, v in result.items() if k != "wraps"}, len(rows), "wraps")
    out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("turns", "wraps", "cut", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--maps", type=Path, help="save the sheet numbers here")
    cli.add_argument("--second", type=Path, help="his second_layers as well")
    cli.add_argument(
        "--doubtful", type=Path, help="his masks, to leave these places out"
    )
    a = cli.parse_args()
    main(a.turns, a.wraps, a.cut, a.out, a.maps, a.second, a.doubtful)
