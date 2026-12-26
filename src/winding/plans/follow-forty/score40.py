"""score40.py: the forty walks of follow_forty_plan.md. First his published lengths have to come out, then ours count."""
import csv, json, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import label, zoom
from scipy.spatial import cKDTree

HERE = Path.home() / "Documents/postel/onesheet_fit/cat40"; R = HERE / "ridge/continuation/contact139/recovery"; LIMIT, MM = 4.5, 0.009362


def dense(grid, ok, times):
    fine = np.stack([zoom(np.where(ok, grid[..., k], 0.0), times, order=1) for k in range(3)], -1)
    return fine, zoom(ok.astype(float), times, order=1) > 0.999


def length(points, walk):
    """mm along the walk to the first place more than 4.5 voxels from the surface, and the distance everywhere."""
    d = cKDTree(points).query(walk)[0]; bad = np.flatnonzero(d > LIMIT)
    return round(float((bad[0] if len(bad) else len(walk) - 1) * MM), 6), d


def numbers(v):
    v = np.array(v); return {"mean capped at 2 mm": round(float(np.minimum(v, 2).mean()), 3), "median mm": round(float(np.median(v)), 3), "reach 1 mm": int((v >= 1).sum()), "reach 2 mm": int((v >= 2).sum()), "walks": len(v)}


published = {}
for sample, table in (("draw", "test.csv"), ("second", "second.csv")):
    for r in csv.DictReader(open(R / table)): published[sample, int(r["nr"])] = float(r["base_mm"]), float(r["recovered_mm"])
rows = []
for (sample, nr), (base, recovered) in published.items():
    z = np.load(HERE / f"test/{sample}_{nr:02d}.npz"); walk = z["ahead"]; out = {"set": sample, "nr": nr, "his digest": bool(z["digest"]), "his mm, published": base}
    for name in ("his", "edit"):
        g = z[name][..., ::-1]; fine, ok = dense(g, (g > 0).all(-1), 5); out[name] = length(fine[ok], walk)[0]
        if name == "his": his = cKDTree(fine[ok])
    fine, ok = dense(z["ours"], z["known"], 2); out["ours"], off = length(fine[ok], walk)
    near = np.full(ok.shape, np.inf); near[ok] = his.query(fine[ok])[0]; parts = label(near <= 4)[0]; m = np.array(ok.shape) // 2; same = (parts == parts[tuple(m)]) & (parts > 0)
    at = cKDTree(fine[ok]).query(walk)[1]; far = np.arange(len(walk)) * MM >= 0.5; s = same[ok][at]
    out["agree"] = [int((s & far).sum()), int((s & far & (off <= LIMIT)).sum()), int((~s & far).sum()), int((~s & far & (off <= LIMIT)).sum())]; rows.append(out | {"his recovered mm, published": recovered})
miss = max(abs(r["his"] - r["his mm, published"]) for r in rows); print("walks", len(rows), "| his digests the same:", sum(r["his digest"] for r in rows), "| largest difference to his published lengths:", round(miss, 3), "mm")
if miss > 0.02: sys.exit("my scorer does not give his lengths: use his")
ours, his = (np.array([r[k] for r in rows]) for k in ("ours", "his mm, published")); gain = np.minimum(ours, 2) - np.minimum(his, 2)
draw = np.random.default_rng(0).integers(len(gain), size=(10_000, len(gain))); low, high = np.percentile(gain[draw].mean(1), (2.5, 97.5))
result = {"ours": numbers(ours), "his": numbers(his), "his recovered": numbers([r["his recovered mm, published"] for r in rows]), "difference": [round(float(x), 3) for x in (gain.mean(), low, high)], "longer, shorter, same": [int((gain > 0).sum()), int((gain < 0).sum()), int((gain == 0).sum())]}
result["claim 1"], result["claim 2"] = bool(low > 0), bool((ours >= 2).sum() > 6)
for s in ("draw", "second"): k = np.array([r["set"] == s for r in rows]); result[f"set {s}"] = {"ours": numbers(ours[k]), "his": numbers(his[k])}
k = np.array([not (r["set"] == "draw" and r["nr"] == 18) for r in rows]); g = gain[k]; draw = np.random.default_rng(0).integers(len(g), size=(10_000, len(g)))
result["without number 18 of the first set"] = [round(float(x), 3) for x in (g.mean(), *np.percentile(g[draw].mean(1), (2.5, 97.5)))]
a = np.array([r["agree"] for r in rows]).sum(0); result["beyond 0.5 mm: right where both methods agree, and where not"] = [round(a[1] / a[0], 3), round(a[3] / a[2], 3), f"agree at {a[0] / (a[0] + a[2]):.0%}"]
print(json.dumps(result, indent=1)); (HERE / "forty.json").write_text(json.dumps({"summary": result, "walks": rows}, indent=1))
