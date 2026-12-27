"""Does the start P lie on the sheet of the fibre that decides the place? python3 start_check.py FOLLOW_SHEET_FOLDER OUT_FOLDER ANSWERS.json > starts.csv
FOLLOW_SHEET_FOLDER holds follow_sheet.py, OUT_FOLDER its surfaces from the old starts, ANSWERS.json comes from score78.py. Reads on_fibre.csv (start78.py) and Abd Elilah's two lists.
The surface goes exactly through P. For every place: how far the fibre beside P lies off that surface, and, from 19 um on, how dark the CT is between the two:
the lowest grey level as a share of the lower of the two sheets' own. Below 0.75 I call it a clear gap.
The plan of the second test counted 49 places beyond 20 um, not 50, because I had read the fibres in steps of 2 voxels then, not 1."""
import csv, json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, tifffile
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
sys.path.insert(0, sys.argv[1]); from follow_sheet import Volume

ROOT = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"; UM = 2.399
SCANS = {"PHerc0139": "20260102150214-2.399um-0.2m-78keV-masked", "PHerc1451": "20260319101107-2.399um-0.2m-78keV-masked"}
ct = {s: Volume(f"{ROOT}/{s}/volumes/{v}.zarr", 2) for s, v in SCANS.items()}
fibre = {(r["scroll"], r["place"]): np.array([float(r[c]) for c in "zyx"]) for r in csv.DictReader(open("on_fibre.csv")) if r["mark"] == "P"}


def check(r):
    k = r["scroll"], r["place"]; tif = next((Path(sys.argv[2]) / "_".join(k)).glob("*.tifxyz")); g = np.stack([tifffile.imread(tif / f"{c}.tif") for c in "zyx"], -1).reshape(-1, 3); g = g[g[:, 0] > 0]
    off, i = cKDTree(g).query(fibre[k]); out = r | {"off": round(float(off) * UM, 1)}; F, S = ((q + 0.5) / 4 - 0.5 for q in (fibre[k], g[i])); d = np.linalg.norm(F - S)
    if d < 2: return out
    n = (F - S) / d; a = np.cross(n, [1, 0, 0]); a = np.cross(n, [0, 1, 0]) if np.linalg.norm(a) < 0.3 else a; a /= np.linalg.norm(a); b = np.cross(n, a); disc = [(i, j) for i in (-3, -1.5, 0, 1.5, 3) for j in (-3, -1.5, 0, 1.5, 3)]
    low = np.floor(np.minimum(F, S)).astype(int) - 14; box = gaussian_filter(ct[k[0]].box(low, np.ceil(np.maximum(F, S)).astype(int) + 15), 0.7); t = np.arange(-7, d + 7.01, 0.25)
    p = np.mean([map_coordinates(box, (S - low + i * a + j * b + t[:, None] * n).T, order=1) for i, j in disc], 0); top = min(p[np.abs(t - v) <= 2.5].max() for v in (0, d))
    return out | {"dark": round(float(p[(t > 0) & (t < d)].min() / top), 2)}


with ThreadPoolExecutor(6) as pool: rows = list(pool.map(check, json.loads(Path(sys.argv[3]).read_text())["places"]))
out = csv.writer(sys.stdout, lineterminator="\n"); out.writerow(["scroll", "place", "answer", "fibre_um_off_the_surface", "darkest_between_them"])
for r in rows: out.writerow([r["scroll"], r["place"], r["answer"], r["off"], r.get("dark", "")])
um = np.array([r["off"] for r in rows]); dark = np.array([r.get("dark", 1.0) for r in rows]); a = np.array([r["answer"] for r in rows]); count = lambda q: ", ".join(f"{(a[q] == n).sum()} {n}" for n in ("right", "wrong", "none"))
print(f"within 20 um: {count(um <= 20)} | farther: {count(um > 20)} | farther than 45 um: {(um > 45).sum()}, {((um > 45) & (dark < 0.75)).sum()} of them with a clear gap", file=sys.stderr)
