"""Flatten a tifxyz strip the way Villa's grower does (igl SLIM, symmetric Dirichlet, free border) and lay it out evenly with the scroll's axis upright. title_flat.py IN OUT
Uses nothing of the team's title surface."""

import json
import sys
from pathlib import Path

import igl
import numpy as np
import tifffile
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import binary_opening, label
from scipy.spatial import cKDTree

src, out = Path(sys.argv[1]), Path(sys.argv[2])
STEP = 20.0
g = np.stack([tifffile.imread(src / f"{c}.tif") for c in "xyz"], -1).astype(float)
ok = g[..., 2] > 0
cell = ok[:-1, :-1] & ok[:-1, 1:] & ok[1:, :-1] & ok[1:, 1:]
lab, _ = label(binary_opening(cell, np.ones((2, 2))))
cell = lab == 1 + np.argmax(np.bincount(lab[lab > 0])[1:])
use = np.zeros(ok.shape, bool)
r, c = np.where(cell)
for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)):
    use[r + a, c + b] = True
vid = -np.ones(ok.shape, int)
vid[use] = np.arange(use.sum())
v = g[use]
rows, cols = np.where(use)
uv = np.stack([cols, rows], 1) * STEP
f = np.concatenate(
    [
        np.stack([vid[r, c], vid[r, c + 1], vid[r + 1, c]], 1),
        np.stack([vid[r, c + 1], vid[r + 1, c + 1], vid[r + 1, c]], 1),
    ]
).astype(np.int32)


def stretch(q):
    p0, p1, p2 = (v[f[:, i]] for i in range(3))
    q0, q1, q2 = (q[f[:, i]] for i in range(3))
    s = np.linalg.svd(
        np.einsum(
            "fik,fkj->fij",
            np.stack([p1 - p0, p2 - p0], 2),
            np.linalg.inv(np.stack([q1 - q0, q2 - q0], 2)),
        ),
        compute_uv=False,
    )
    return [
        round(float(x), 3)
        for x in (*np.percentile(s[:, 1], [5, 50]), *np.percentile(s[:, 0], [50, 95]))
    ]


print("stretch before (5%, 50% small, 50%, 95% large):", stretch(uv))
F = np.asfortranarray
data = igl.slim_precompute(
    F(v),
    F(f),
    F(uv.astype(float)),
    igl.SYMMETRIC_DIRICHLET,
    np.zeros(0, np.int32),
    F(np.zeros((0, 2))),
    0.0,
)
uv = np.asarray(igl.slim_solve(data, 80))
print("stretch after:", stretch(uv))
A = np.c_[uv, np.ones(len(uv))]
d = np.linalg.lstsq(A, v[:, 2], rcond=None)[0][:2]
d /= np.linalg.norm(d)
d = d if d[1] > 0 else -d
print(
    "the axis stood",
    round(float(np.degrees(np.arctan2(d[0], d[1]))), 1),
    "degrees off upright",
)
uv = uv @ np.array([[d[1], d[0]], [-d[0], d[1]]])
uv -= uv.min(0)
nx, ny = (np.ceil(uv.max(0) / STEP)).astype(int) + 1
q = np.stack(np.meshgrid(np.arange(nx), np.arange(ny)), -1) * STEP
p = LinearNDInterpolator(uv, v)(q)
near = cKDTree(uv).query(q)[0] < 1.3 * STEP
good = near & np.isfinite(p).all(-1)
print("strip", good.shape, "filled", round(float(good.mean()), 3))
out.mkdir(parents=True, exist_ok=True)
for k, n in enumerate("xyz"):
    tifffile.imwrite(out / f"{n}.tif", np.where(good, p[..., k], -1).astype("f4"))
(out / "meta.json").write_text(
    json.dumps(
        {
            "format": "tifxyz",
            "type": "seg",
            "uuid": out.name,
            "scale": [1 / STEP, 1 / STEP],
        },
        indent=1,
    )
)
