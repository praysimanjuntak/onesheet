"""score100.py: the answers of follow_sheet.py --places at the hundred places against the fibres."""
import csv, glob, json, os
from pathlib import Path
import numpy as np
C = Path.home() / "Documents/postel/onesheet_fit/cat40"
says = {r["place"]: r for f in glob.glob(str(C / "hundred/part*/answers.csv")) for r in csv.DictReader(open(f))}
truth = json.loads((C / "hundred-truth.json").read_text()); rows = []
for x in truth:
    got = says[x["nr"]]["goes_with"]; meta = json.loads(next(C.glob(f"hundred/part*/place_{x['nr']}.tifxyz/meta.json")).read_text())
    rows.append(x | {"goes with": got, "um from the sheet": says[x["nr"]]["um_from_the_sheet"], "agreement within 1 mm": meta["agreement"]["1 mm"], "answer": "none" if got == "none" else "right" if got == x["right"] else "wrong"})
a = np.array([r["answer"] for r in rows]); half = np.array([r["right"] for r in rows]); pick = np.random.default_rng(0).integers(len(a), size=(10_000, len(a)))
count = lambda k: {n: int((a[k] == n).sum()) for n in ("right", "wrong", "none")}
share = lambda b: (b == "right").sum(-1) / np.maximum(((b == "right") | (b == "wrong")).sum(-1), 1)
out = {"all": count(slice(None)), "right when it answers": [round(float(v), 3) for v in (share(a), *np.percentile(share(a[pick]), (2.5, 97.5)))]}
for m in sorted(set(half)): out[f"places where the fibre lies on {m}"] = count(half == m)
g = np.array([r["agreement within 1 mm"] for r in rows]); out["six runs agree at 90% or more"], out["they do not"] = count(g >= 0.9), count(g < 0.9)
out["claim 1"] = bool(share(a) >= 0.8); out["claim 2"] = all(count(half == m)["right"] >= 3 * count(half == m)["wrong"] for m in set(half))
print(json.dumps(out, indent=1)); (C / "hundred-scored.json").write_text(json.dumps({"summary": out, "places": rows}, indent=1))
