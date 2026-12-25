"""Do grown patches stay on one sheet where an ATLAS-15k patch follows that sheet?

atlas_judge.py ATLAS.npz VOXEL_UM PATCHES TABLE.csv OUT.json [--show]. A vertex of a grown patch counts when it lies
straight above or below an ATLAS patch, at most 400 um away. It is on the ATLAS sheet up to 45 um and off it from 75 um,
about half the spacing of the sheets. A grown patch counts with at least 5 vertices on the sheet and 10 in all. Pairs of
one vertex on and one off the sheet are wrong pairs. Intervals draw whole ATLAS patches again.
"""
import csv, json, sys, numpy as np, tifffile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from scipy.spatial import cKDTree
def main(atlas, um, patches, table, out, *show):
    um = float(um); a = np.load(atlas); P, N, owner = a["points"], a["normals"], a["owner"]; reach, on, off, side = 400 / um, 45 / um, 75 / um, 4.0; rows = {r["patch"]: r for r in csv.DictReader(open(table))}; names = sorted(rows)
    def load(n): g = np.stack([tifffile.imread(Path(patches) / n / f"{c}.tif") for c in "zyx"], -1).astype("f4"); return g[(g > 0).all(-1)]
    with ThreadPoolExecutor(8) as pool: parts = list(pool.map(load, names))
    V = np.concatenate(parts); own = np.repeat(np.arange(len(names)), [len(p) for p in parts]); found, every = [], []
    for k in range(owner.max() + 1):
        q, n = P[owner == k], N[owner == k]; near = np.flatnonzero(((V > q.min(0) - reach) & (V < q.max(0) + reach)).all(1))
        if not len(near): continue
        d, j = cKDTree(q).query(V[near], distance_upper_bound=reach, workers=8); hit = np.isfinite(d); near, j = near[hit], j[hit]; e = V[near] - q[j]; up = (e * n[j]).sum(1); ok = np.maximum((e * e).sum(1) - up * up, 0) < side * side; near, up = near[ok], np.abs(up[ok]); every.append(up)
        for b in np.unique(own[near]):
            h = up[own[near] == b]; m, i, o = len(h), int((h <= on).sum()), int((h > off).sum())
            if m >= 10 and i >= 5: found.append((k, int(b), m, 2 * i * o / (m * (m - 1))))
    if show: h = np.histogram(np.concatenate(every) * um, np.arange(0, 401, 25))[0]; print("distance in um, by 25:", (h / h.sum()).round(3).tolist())
    k, b, m, wrong = (np.array(x) for x in zip(*found)); used = np.array([rows[names[i]]["used"] == "1" for i in b]); w = np.sqrt(m); rng = np.random.default_rng(1); s = {"atlas patches": int(len(np.unique(k))), "of": int(owner.max() + 1), "judged": int(len(np.unique(b)))}
    for label, mask in (("all", np.ones(len(k), bool)), ("kept", used), ("left out", ~used)):
        value = np.bincount(k[mask], (w * wrong)[mask], owner.max() + 1); weight = np.bincount(k[mask], w[mask], owner.max() + 1); pick = rng.integers(len(weight), size=(4000, len(weight))); t = weight[pick].sum(1); s[label] = [float(value.sum() / weight.sum()), *np.percentile((value[pick].sum(1) / np.maximum(t, 1e-9))[t > 0], [2.5, 97.5]).tolist(), int(len(np.unique(b[mask])))]
    print("ATLAS", Path(atlas).stem, {x: (y if not isinstance(y, list) else [round(z, 4) for z in y]) for x, y in s.items()}, flush=True); json.dump(s | {"rows": [[int(x), names[y], int(z), u] for x, y, z, u in zip(k, b, m, wrong)]}, open(out, "w"))
if __name__ == "__main__": main(*sys.argv[1:])
