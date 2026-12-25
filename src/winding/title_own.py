"""The part of the fit's own windings where the title lies, as one evenly spaced tifxyz strip. title_own.py MESHES TEAM_TITLE OUT [_spliced]
The fitter spaces its columns by angle, so in a squeezed core letters come out stretched. Here the columns are put at equal lengths along the sheet instead.
The team's surface is only used to know where to cut."""

import json
import sys
from pathlib import Path

import numpy as np
import tifffile
from scipy.spatial import cKDTree

D, team, out = map(Path, sys.argv[1:4])
tail = sys.argv[4] if len(sys.argv) > 4 else ""
STEP = 20.0


def g(d):
    a = np.stack([tifffile.imread(d / f"{c}.tif") for c in "xyz"], -1).astype(float)
    a[a[..., 2] <= 0] = np.nan
    return a


t = g(team)
t = t[np.isfinite(t).all(-1)]
names = sorted(d.name for d in D.iterdir() if d.is_dir() and d.name[1:].isdigit())
mesh = {n: g(D / (n + tail)) for n in names}
dist = np.stack(
    [cKDTree(a[np.isfinite(a).all(-1)]).query(t, workers=6)[0] for a in mesh.values()]
)
best = dist.argmin(0)
use = [i for i in range(len(names)) if (best == i).mean() > 0.02]
a, b = mesh[names[use[0]]], mesh[names[use[0] + 1]]
m = min(len(a), len(b))
gap = lambda p, q: np.nanmedian(np.linalg.norm(p - q, axis=-1))
up, down = gap(a[:m, -1], b[:m, 0]), gap(b[:m, -1], a[:m, 0])
order = range(use[0], use[-1] + 1) if up < down else range(use[-1], use[0] - 1, -1)
rows = min(len(mesh[names[i]]) for i in order)
s = np.concatenate([mesh[names[i]][:rows] for i in order], 1)
print(
    "windings",
    [names[i] for i in order],
    "gap up",
    round(up, 1),
    "down",
    round(down, 1),
    "columns",
    s.shape,
)
s = s[:, np.isfinite(s).all(-1).sum(0) > 5]
step = np.nanmedian(np.linalg.norm(np.diff(s, axis=1), axis=-1), axis=0)
x = np.r_[0, np.cumsum(step)]
print("column steps before, voxels:", np.percentile(step, [5, 50, 95]).round(1))
high = np.nanmedian(np.linalg.norm(np.diff(s, axis=0), axis=-1), axis=1)
keep = np.isfinite(high)
r0 = np.flatnonzero(keep)[0]
r1 = np.flatnonzero(keep)[-1] + 2
s = s[r0:r1]
y = np.r_[0, np.cumsum(np.nan_to_num(high[r0 : r1 - 1], nan=STEP))]
nx, ny = np.arange(0, x[-1], STEP), np.arange(0, y[-1], STEP)


def along(v, old, new):  # linear, and empty where one of the two neighbours is empty
    i = np.clip(np.searchsorted(old, new, side="right") - 1, 0, len(old) - 2)
    f = ((new - old[i]) / np.maximum(old[i + 1] - old[i], 1e-6)).reshape(
        -1, *[1] * (v.ndim - 1)
    )
    return v[i] * (1 - f) + v[i + 1] * f


s = along(s, y, ny)
s = along(s.swapaxes(0, 1), x, nx).swapaxes(0, 1)
ok = np.isfinite(s).all(-1)
q, i = cKDTree(s[ok]).query(t)
at = np.argwhere(ok)[i[q < 12]]
lo, hi = (
    np.maximum(np.percentile(at, 1, axis=0).astype(int) - 6, 0),
    np.percentile(at, 99, axis=0).astype(int) + 7,
)
s, ok = s[lo[0] : hi[0], lo[1] : hi[1]], ok[lo[0] : hi[0], lo[1] : hi[1]]
print(
    "strip",
    s.shape,
    "of",
    len(ny),
    len(nx),
    "title vertices on it",
    round(float((q < 14).mean()), 3),
)
out.mkdir(parents=True, exist_ok=True)
for k, c in enumerate("xyz"):
    tifffile.imwrite(out / f"{c}.tif", np.where(ok, s[..., k], -1).astype("f4"))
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
