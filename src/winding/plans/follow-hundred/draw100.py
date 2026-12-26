"""draw100.py: 100 places in PHerc0139 where Abd Elilah's list has two unrollings part and a fibre traced by hand decides between them.

A fibre decides a place if it runs along one mark (at most 24 voxels of 9.36 um along the sheet and 3 across it, across is the
direction from one mark to the other) and at least 7 across from the other mark. The question to follow_sheet.py --places starts
on that fibre, 1.03 mm before (110 voxels). It gets that point as P and the two marks of the list, not which one is right.
Order by SHA-256 of "place/fibre", one place per fibre, one start within 2.2 mm. Left out: places on which two fibres
disagree, and starts within 2.2 mm of any place I had used before (132 starts of mine, AnonymousCat's 40, AndreasHad's 12)."""
import csv, json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

H = Path.home() / "Documents/postel/onesheet_fit"; C = H / "cat40"; A, E = "AndreasHad04", "Abd Elilah"
tr = json.loads((C / "public/r2.json").read_text()); t = np.array(tr["transformation_matrix"]); d = tr["deformation"]; c, w, b = (np.array(d[k]) for k in ("control_points", "weights", "affine"))
def coarse(x): y = x @ t[:, :3].T + t[:, 3]; u = (x - d["centre"]) / d["scale"]; return y + b[0] + u @ b[1:] - (cdist(x, c) / d["scale"]) @ w
z = np.load(C / "fibres_coarse.npz"); X, tag, along = z["X"], z["tag"], z["along"]; T = cKDTree(X); files = sorted((H / "fib/all0139").glob("*.json"))
lo = {f: along[tag == f].min() for f in np.unique(tag)}; hi = {f: along[tag == f].max() for f in np.unique(tag)}
P, F = defaultdict(dict), defaultdict(dict)
for r in csv.DictReader(open(C / "public/catalog.csv")): P[r["place"]][r["mark"]] = np.array([float(r[k + "_9um"]) for k in "xyz"]); F[r["place"]][r["mark"]] = [r[k] for k in "zyx"]
found, says = {}, defaultdict(set)
for k, v in P.items():
    gap = np.linalg.norm(v[A] - v[E])
    if gap < 8: continue
    n = (v[A] - v[E]) / gap
    for m, o in ((A, E), (E, A)):
        for i in T.query_ball_point(v[m], np.hypot(24, 3)):
            q = X[i] - v[m]; up = q @ n; flat = float(np.linalg.norm(q - up * n))
            if abs(up) > 3 or flat > 24 or abs((X[i] - v[o]) @ n) < 7: continue
            says[k].add(m); key = (k, int(tag[i]))
            if key not in found or flat < found[key][0]: found[key] = (flat, m, int(i))
old = [np.load(f, allow_pickle=True)["fibre"] for f in sorted((H / "blind/keep/devcuts").glob("*.npz"))]
used = [coarse(np.array([p[len(p) // 2] for p in old])[:, ::-1] * 4 + 1.5)]
for s in ("draw", "second"): used.append(np.array([[int(r[k]) for k in "xyz"] for r in csv.DictReader(open(C / f"public/inputs/{s}/starts.csv"))], float))
used.append(np.array([[float(r[k]) for k in "xyz"] for r in csv.DictReader(open(C / "twelve.csv"))])); used = np.vstack(used); print("places used before", len(used))
order = sorted(found, key=lambda q: sha256(f"{q[0]}/{files[q[1]].stem}".encode()).hexdigest()); rows, truth, fibres, starts = [], [], set(), used
for k, f in order:
    if len(truth) == 100: break
    if len(says[k]) > 1 or f in fibres or k in {x["place"] for x in truth}: continue
    flat, m, i = found[k, f]; ways = [s for s in (1, -1) if lo[f] <= along[i] - s * 110 * 9.362 / 9.596 <= hi[f]]
    if not ways: continue
    way = ways[int(sha256(f"{k}/{files[f].stem}/way".encode()).hexdigest(), 16) % len(ways)]
    x = np.array(json.loads(files[f].read_text())["line_points"], float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
    p = np.array([np.interp((along[i] - way * 110 * 9.362 / 9.596) * 4, s, x[:, j]) for j in range(3)]); q = coarse(p[None])[0]
    if np.linalg.norm(starts - q, axis=1).min() < 235: continue
    starts = np.vstack([starts, q]); fibres.add(f); name = f"{len(truth) + 1:03d}"
    rows += [[name, "P", *np.round(p[::-1], 1)], [name, A, *F[k][A]], [name, E, *F[k][E]]]
    truth.append({"nr": name, "place": k, "fibre": files[f].stem, "right": m, "along the sheet, voxels": round(flat, 1), "from the start, mm": round(float(np.linalg.norm(P[k][m] - q)) * .009362, 2)})
with open(C / "hundred.csv", "w", newline="") as g: q = csv.writer(g, lineterminator="\n"); q.writerow(["place", "mark", "z", "y", "x"]); q.writerows(rows)
(C / "hundred-truth.json").write_text(json.dumps(truth, indent=1) + "\n")
print(len(truth), "places; right by the fibre:", {m: sum(x["right"] == m for x in truth) for m in (A, E)}, "| from the start, mm:", np.percentile([x["from the start, mm"] for x in truth], (0, 50, 100)))
for f in ("hundred.csv", "hundred-truth.json"): print(f, sha256((C / f).read_bytes()).hexdigest())
