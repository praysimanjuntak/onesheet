"""The 78 places again, with the start moved from P onto the fibre that decides: python3 start78.py STORE_FOLDER > on_fibre.csv
STORE_FOLDER holds PHerc0139.vcobj and PHerc1451.vcobj, the team's fibre stores (dl.ash2txt.org/other/annotators/fibers_db, objects-hosted-v22.vcobj).
Reads places78.csv, places_fibres_through_P.csv and Abd Elilah's two lists from this folder. The marks stay as they are."""
import collections, csv, json, re, sqlite3, sys
from pathlib import Path
import numpy as np

rd = lambda f: list(csv.DictReader(open(f))); key = {(r["scroll"], r["place"]): re.split(r"[ ;|,]+", r["fibres"].strip()) for r in rd("places_fibres_through_P.csv")}
want = {n for v in key.values() for n in v}; fibres = {}; out = csv.writer(sys.stdout, lineterminator="\n"); out.writerow(["scroll", "place", "mark", "z", "y", "x"])
for s in ("PHerc0139", "PHerc1451"):
    c = sqlite3.connect(f"file:{Path(sys.argv[1]) / s}.vcobj?mode=ro", uri=True); chunk = lambda h: c.execute("select data from geometry_chunks where hash=?", (bytes.fromhex(h),)).fetchone()
    for name, m in c.execute("select o.name, o.geometry_manifest from objects o join fibers f on f.object_id=o.id where o.kind='fiber' and o.state=0").fetchall():
        if Path(name).stem not in want or not m: continue
        a = json.loads(m)["arrays"]["line_points"]; x = np.frombuffer(b"".join(chunk(h)[0] for h in a["chunks"]), a["dtype"]).reshape(a["shape"]).astype(float)
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]; q = np.r_[True, np.diff(d) > 0]; t = np.arange(0, d[-1], 1.0)
        fibres[Path(name).stem] = np.stack([np.interp(t, d[q], x[q, i]) for i in range(3)], -1)
    marks = collections.defaultdict(dict)
    for r in rd(f"{s}_all_places.csv"): marks[r["place"]][r["mark"]] = [r[k] for k in "zyx"]
    for r in rd("places78.csv"):
        if r["scroll"] != s: continue
        k = r["place"]; p = np.array(marks[k]["P"], float)[::-1]; near = min((fibres[n][np.linalg.norm(fibres[n] - p, axis=1).argmin()] for n in key[s, k] if n in fibres), key=lambda v: np.linalg.norm(v - p))
        out.writerow([s, k, "P", *np.round(near[::-1], 1)])
        for m in ("AndreasHad04", "Abd Elilah"): out.writerow([s, k, m, *marks[k][m]])
