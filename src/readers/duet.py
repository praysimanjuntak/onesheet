"""Duet evaluation coordinates. Pair by geometry only; score the two annotations separately."""

import itertools
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from blocks import interpolate
from sources import ROOT, SRC, mesh

HOME = ROOT / "duet"
PACK = HOME / "pack"
TEST = ROOT / "v3/test"
PLAN = json.loads(Path(__file__).with_name("duet_protocol.json").read_text())
SCROLLS = {"0841": 9.366, "1447": 8.64}
LABELS = {
    "0841": "c605fb9bd68918aefbf27e06aafb6ab67aee34e3d5a321e8f2a34eaefea7f607",
    "1447": "553696416faa16c34a59a663938b66de548e644842eceaf426b2a06ac5809507",
}


def narrow(labels):
    """A short, explicitly bounded ink run along at least one image axis."""
    ink = labels == 2
    result = np.zeros_like(ink)
    for a, out in ((labels, result), (labels.T, result.T)):
        edges = []
        for side in (a, a[:, ::-1]):
            hit = np.zeros_like(side, dtype=bool)
            for _ in range(8):
                hit[:, 1:] = (side[:, 1:] == 2) & ((side[:, :-1] == 1) | hit[:, :-1])
            edges.append(hit)
        out |= edges[0] & edges[1][:, ::-1]
    return result


def surface(case):
    grid = mesh(SRC / case["segment"])
    y = np.load(TEST / f"{case['sid']}-labels.npy", mmap_mode="r")
    rc = (2 * np.argwhere(y[::2, ::2])).astype("i4")
    uv = rc + np.array(case["origin"], "i4")
    step = 20 if case["scroll"] == "0841" else 4
    # Half-pixel convention on the official 20-grid; integer vertices on Nader's 4-grid.
    ij = uv // step
    ok = (ij + 1 < grid.shape[:2]).all(1)
    r, c = ij[ok].T
    quad = np.stack([grid[r, c], grid[r, c + 1], grid[r + 1, c], grid[r + 1, c + 1]], 1)
    offset = 0.5 if step == 20 else 0
    xyz, normal, area = interpolate(
        quad, ((uv[ok] % step + offset) / step).astype("f4")
    )
    good = (quad > 0).all((1, 2)) & (area > 0.4 * step**2) & (area < 2.1 * step**2)
    pos = tuple(rc[ok][good].T)
    return {
        "xyz": xyz[good],
        "n": normal[good],
        "uv": uv[ok][good],
        "ink": y[pos] - 1,
        "narrow": narrow(y)[pos],
    }


def links(a, b):
    """Project along the normal instead of snapping to a nearby UV mask boundary."""
    tree = cKDTree(b["xyz"])
    best = np.full(len(a["xyz"]), np.inf)
    target = np.empty(len(best), dtype=int)
    for depth in (12, 24, 36, 48, 56):
        for sign in (-1, 1):
            distance, j = tree.query(
                a["xyz"] + sign * depth * a["n"], distance_upper_bound=8, workers=4
            )
            i = np.flatnonzero(distance < 8)
            j = j[i]
            v = b["xyz"][j] - a["xyz"][i]
            d = np.linalg.norm(v, axis=1)
            u, w = a["n"][i], b["n"][j]
            align = (u * w).sum(1)
            p, q = (v * u).sum(1), (v * w).sum(1)
            transverse = np.linalg.norm(np.cross(v, u + w), axis=1) / np.sqrt(
                np.maximum(1e-6, 2 + 2 * align)
            )
            cost = transverse + 0.025 * d
            ok = (
                (d >= 12)
                & (d <= 56)
                & (align >= 0.9)
                & (np.minimum(sign * p, sign * q) >= 0.92 * d)
                & (transverse <= 3.5)
                & (cost < best[i])
            )
            best[i[ok]] = cost[ok]
            target[i[ok]] = j[ok]
    i = np.flatnonzero(np.isfinite(best))
    return i, target[i], best[i]


def pair_scroll(cases):
    surfaces = [surface(c) for c in cases]
    candidates = []
    for ia, ib in itertools.combinations(range(len(cases)), 2):
        i, j, cost = links(surfaces[ia], surfaces[ib])
        candidates.extend(
            (value, ia, ib, u, v) for value, u, v in zip(cost, i, j, strict=True)
        )
    # A pixel cannot be reused in a different comparison on the same scroll.
    used = [np.zeros(len(t["uv"]), bool) for t in surfaces]
    groups = {}
    for _, a, b, i, j in sorted(candidates):
        if used[a][i] or used[b][j]:
            continue
        used[a][i] = used[b][j] = True
        groups.setdefault((a, b), []).append((i, j))
    tables = []
    for (a, b), pairs in sorted(groups.items()):
        data = {}
        ends = []
        for side, idx, k in zip("ab", (a, b), np.asarray(sorted(pairs)).T, strict=True):
            row = surfaces[idx]
            data[side + "_segment"] = [cases[idx]["sid"]] * len(k)
            data[side + "_row"], data[side + "_col"] = row["uv"][k].T
            data[side + "_ink"] = row["ink"][k]
            data[side + "_narrow"] = row["narrow"][k]
            ends.append(row["xyz"][k])
            for axis, v, n in zip("xyz", ends[-1].T, row["n"][k].T, strict=True):
                data[f"{side}_{axis}"] = v
                data[f"{side}_n{axis}"] = n
        data["distance"] = np.linalg.norm(ends[0] - ends[1], axis=1)
        tables.append(pa.table(data))
        print(cases[a]["sid"], cases[b]["sid"], len(pairs), flush=True)
    return pa.concat_tables(tables)


def endpoints(table):
    """Native level-zero XYZ, shape (pairs, 2, 3)."""
    return np.stack(
        [np.column_stack([table[f"{s}_{d}"].to_numpy() for d in "xyz"]) for s in "ab"],
        axis=1,
    )


def main():
    HOME.mkdir(exist_ok=True)
    cases = json.loads((TEST / "cases.json").read_text())
    for obj in SCROLLS:
        table = pair_scroll([c for c in cases if c["scroll"] == obj])
        pq.write_table(table, HOME / f"{obj}-geometry.parquet", compression="zstd")


if __name__ == "__main__":
    main()
