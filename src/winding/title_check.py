"""Claim 1 of plans/title-test.md, and the fit's own surface on the grid of a known mesh.

Needs mesh_windings.py and render_mesh.py of github.com/praysimanjuntak/windcon on the path, in the environment of Villa's spiral fitter.

title_check.py CHECKPOINT UMBILICUS MESH OUT: the share of the mesh's vertices whose winding coordinate lies within 0.45 of one whole winding.
Then every vertex moves along its normal onto that winding of the fit (OUT/fit_0) and onto the neighbours (OUT/fit_-1, OUT/fit_1), as tifxyz.
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import tifffile
import torch
from mesh_windings import fitted_transform, turns, winding_coordinate
from render_mesh import load_mesh, node_normals

ckpt, umb, mesh, out = map(Path, sys.argv[1:5])
out.mkdir(parents=True, exist_ok=True)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
STEPS = np.arange(-60, 60.5, 1.0)
with torch.inference_mode():
    transform, dr, (lo, hi) = fitted_transform(ckpt, umb, device)
    xyz, valid, _ = load_mesh(mesh)
    xyz = xyz.astype(np.float64)
    normal = node_normals(xyz, valid)
    whole = int(valid.sum())
    valid &= (xyz[..., 2] >= lo) & (xyz[..., 2] < hi)
    w, theta = np.zeros(valid.shape), np.zeros(valid.shape)
    w[valid], theta[valid] = winding_coordinate(transform, dr, xyz[valid], device)
    turn, part = turns(theta, valid)
    c = (w - turn)[part]
    ks = range(int(np.floor(c.min())) - 1, int(np.ceil(c.max())) + 2)
    share = {k: float(np.mean(np.abs(c - k) <= 0.45)) for k in ks}
    k0 = max(share, key=share.get)
    p, n, base, th0 = xyz[part], normal[part], turn[part], theta[part]
    line = np.empty((len(STEPS), len(p)))
    for i, t in enumerate(STEPS):
        a, th = winding_coordinate(transform, dr, p + t * n, device)
        line[i] = (
            a - base - np.rint((th0 - th) / (2 * np.pi))
        )  # the coordinate steps by one where the line crosses the seam
rep = {
    "mesh": mesh.name,
    "vertices": whole,
    "inside the fit": int(valid.sum()),
    "connected": int(part.sum()),
    "winding": k0,
    "share within 0.45": share[k0],
    "shares": {str(k): round(v, 4) for k, v in share.items() if v > 0.001},
    "spread 5-95%": float(np.percentile(c, 95) - np.percentile(c, 5)),
}
for d in (0, -1, 1):
    f = line - (k0 + d)
    s = (
        (np.sign(f[:-1]) != np.sign(f[1:]))
        & (np.abs(f[:-1]) < 0.5)
        & (np.abs(f[1:]) < 0.5)
    )
    mid = np.abs(STEPS[:-1] + 0.5)[:, None] + np.where(s, 0, 1e9)
    i = mid.argmin(0)
    j = np.arange(len(p))
    ok = s[i, j]
    t = STEPS[i] + f[i, j] / np.where(ok, f[i, j] - f[i + 1, j], 1)
    q = np.full(xyz.shape, -1.0, "f4")
    g = np.full((len(p), 3), -1.0)
    g[ok] = (p + t[:, None] * n)[ok]
    q[part] = g
    to = out / f"fit_{d}"
    to.mkdir(exist_ok=True)
    for a, name in enumerate("xyz"):
        tifffile.imwrite(to / f"{name}.tif", q[..., a])
    shutil.copy(mesh / "meta.json", to / "meta.json")
    rep[f"winding {d:+d}"] = {
        "found": float(ok.mean()),
        "distance in voxels, median and 90%": [
            float(np.percentile(np.abs(t[ok]), x)) for x in (50, 90)
        ]
        if ok.any()
        else None,
    }
(out / "check.json").write_text(json.dumps(rep, indent=1) + "\n")
print(json.dumps(rep))
