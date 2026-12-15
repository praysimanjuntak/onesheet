"""Exploratory PHerc0841 paired-view benchmark, not an independent third scroll."""

import csv
import itertools
import json

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from blocks import interpolate
from score import binary
from sources import SRC, mesh
from v3_score import HOME, KEYS, OUT


def lattice(c):
    grid = mesh(SRC / c["segment"])
    y = np.load(HOME / "test" / f"{c['sid']}-labels.npy")
    # Sample support, not the positive class or model scores. Keep both
    # viewpoints even where the two annotations give opposite answers.
    rc = np.argwhere(y[::4, ::4] > 0) * 4
    uv = rc + c["origin"]
    r, s = (uv // 20).T
    valid = (r + 1 < grid.shape[0]) & (s + 1 < grid.shape[1])
    rc, uv, r, s = (a[valid] for a in (rc, uv, r, s))
    corners = np.stack(
        [grid[r, s], grid[r, s + 1], grid[r + 1, s], grid[r + 1, s + 1]], 1
    )
    xyz, norm, area = interpolate(corners, ((uv % 20 + 0.5) / 20).astype("f4"))
    ok = (corners > 0).all((1, 2)) & (area > 160) & (area < 840)
    return {
        "xyz": xyz[ok],
        "normal": norm[ok],
        "rc": rc[ok],
        "uv": uv[ok],
        "y": y[tuple(rc[ok].T)] - 1,
    }


def match(left, right):
    a, b = left["xyz"], right["xyz"]
    d, j = cKDTree(b).query(a, distance_upper_bound=5)
    i = np.flatnonzero(d < 5)
    j = j[i]
    if not len(i):
        return i, j
    _, back = cKDTree(a).query(b[j])
    ok = (back == i) & ((left["normal"][i] * right["normal"][j]).sum(1) > 0.98)
    return i[ok], j[ok]


def profiles(a, b, offset):
    # These particular native renders advance opposite the mesh normal.
    # Seven common layers remain in range even at the 5-voxel cutoff.
    x = a[:, 5:12].astype("f4")
    y = np.take_along_axis(
        b, np.arange(5, 12) + np.rint(offset).astype(int)[:, None], axis=1
    ).astype("f4")
    sx, sy = x.std(1), y.std(1)
    cov = ((x - x.mean(1, keepdims=True)) * (y - y.mean(1, keepdims=True))).mean(1)
    rho = cov / np.maximum(1e-6, sx * sy)
    mae = np.abs(x - y).mean(1)
    return (np.minimum(sx, sy) >= 10) & (rho >= 0.8) & (mae <= 20), rho, mae


def evaluate(cases, lattices):
    left, right = lattices
    i, j = match(left, right)
    info = {"segments": [c["sid"] for c in cases], "geometric": len(i)}
    if not len(i):
        return info, []
    delta = right["xyz"][j] - left["xyz"][i]
    distance = np.linalg.norm(delta, axis=1)
    offset = (delta * left["normal"][i]).sum(1)
    samples = []
    rows = []
    for c, g, idx in zip(cases, lattices, (i, j), strict=True):
        rc = tuple(g["rc"][idx].T)
        ct = np.load(HOME / "test" / f"{c['sid']}.npy", mmap_mode="r")
        samples.append(ct[:, rc[0], rc[1]].T)
    ok, rho, mae = profiles(*samples, offset)
    info.update(
        retained=int(ok.sum()),
        median_distance=float(np.median(distance)),
        median_shift=float(np.median(offset)),
        median_aligned_mae=float(np.median(mae)),
        median_raw_mae=float(
            np.median(
                np.abs(samples[0][:, 5:12].astype("f4") - samples[1][:, 5:12]).mean(1)
            )
        ),
    )
    if not ok.any():
        return info, []
    i, j = i[ok], j[ok]
    targets = left["y"][i], right["y"][j]
    info["classes_00_01_10_11"] = np.bincount(
        targets[0] * 2 + targets[1], minlength=4
    ).tolist()
    for u, v in zip(i, j, strict=True):
        row = {}
        for which, c, g, k in zip(("a", "b"), cases, lattices, (u, v), strict=True):
            row.update(
                {
                    f"{which}_" + key: value
                    for key, value in zip(
                        ("sid", "row", "col", "x", "y", "z", "ink"),
                        (c["sid"], *g["uv"][k], *g["xyz"][k], g["y"][k]),
                        strict=True,
                    )
                }
            )
        rows.append(row)
    for name, values in [
        ("distance", distance),
        ("shift", offset),
        ("profile_r", rho),
        ("profile_mae", mae),
    ]:
        for row, v in zip(rows, values[ok], strict=True):
            row[name] = v
    results = {}
    for key in KEYS:
        maps = []
        for which, c, g, k in zip(("a", "b"), cases, lattices, (i, j), strict=True):
            pred = np.load(HOME / "maps" / f"{c['sid']}-{key}.npy", mmap_mode="r")
            q = pred[tuple(g["rc"][k].T)].astype("i4")
            maps.append(q)
            for row, score in zip(rows, q, strict=True):
                row[f"{which}_{key}"] = score
        # Scoring the sum and mean gives identical AP. Evaluate each target
        # separately: there is no pooled truth or label-consensus filtering.
        pooled = maps[0] + maps[1]
        results[key] = [
            {"single": binary(y, m)["ap"], "mean": binary(y, pooled)["ap"]}
            for y, m in zip(targets, maps, strict=True)
        ]
    info["ap"] = results
    return info, rows


def diagram(pairs, cases):
    """Show each disagreement in both native canvases; no UV warping."""
    size = 448
    page = Image.new("RGB", (2 * size + 12, 2 * size + 118), "#101417")
    pen = ImageDraw.Draw(page)
    pen.text(
        (10, 6),
        "PHerc0841   /   Matched CT profiles, different ink labels",
        font_size=21,
        fill="white",
    )
    colors = {(1, 0): "#ff7945", (0, 1): "#23c9fc"}
    pen.text(
        (10, 36),
        "Orange: ink only on the left     Blue: ink only on the right     Navy: not labeled",
        font_size=16,
        fill="white",
    )
    for i, side in enumerate(("a", "b")):
        sid = pairs[0][f"{side}_sid"]
        group = [p for p in pairs if p[f"{side}_sid"] == sid]
        case = next(c for c in cases if c["sid"] == sid)
        rc = np.array([[p[f"{side}_row"], p[f"{side}_col"]] for p in group])
        y, x = (rc.min(0) + rc.max(0) - size) // 2
        row, col = (y, x) - np.asarray(case["origin"])
        region = np.s_[row : row + size, col : col + size]
        labels = np.load(HOME / "test" / f"{sid}-labels.npy", mmap_mode="r")[region]
        pred = np.load(HOME / "maps" / f"{sid}-base.npy", mmap_mode="r")[region]
        if labels.shape != (size, size):
            raise ValueError("overlap crop outside rendered area")
        ref = Image.fromarray(
            np.array([[16, 43, 62], [0, 0, 0], [255, 255, 255]], dtype="u1")[labels]
        )
        marks = ImageDraw.Draw(ref)
        for p, (r, c) in zip(group, rc, strict=True):
            if p["a_ink"] != p["b_ink"]:
                marks.circle(
                    (int(c - x), int(r - y)), 1.6, fill=colors[p["a_ink"], p["b_ink"]]
                )
        left = i * (size + 12)
        pen.text(
            (left + 8, 62),
            f"{sid}    row {row + case['origin'][0]}, col {col + case['origin'][1]}",
            font_size=16,
            fill="white",
        )
        page.paste(ref, (left, 86))
        pen.text(
            (left + 8, 94 + size),
            "Reader V3   /   single view, fixed scale",
            font_size=16,
            fill="white",
        )
        gray = np.clip((pred.astype("f4") / 65535 - 0.25) * 510, 0, 255).astype("u1")
        page.paste(Image.fromarray(gray), (left, 118 + size))
    page.save(OUT / "v3-overlap.png")


def main():
    cases = [
        c
        for c in json.loads((HOME / "test/cases.json").read_text())
        if c["scroll"] == "0841"
    ]
    grids = [lattice(c) for c in cases]
    pairs = []
    reports = []
    for a, b in itertools.combinations(range(len(cases)), 2):
        info, rows = evaluate((cases[a], cases[b]), (grids[a], grids[b]))
        reports.append(info)
        pairs.extend(rows)
    diagram(pairs, cases)
    with (OUT / "v3-overlap.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    summary = json.dumps(reports, indent=2, allow_nan=False)
    print(summary)
    (OUT / "v3-overlap.json").write_text(summary + "\n")


if __name__ == "__main__":
    main()
