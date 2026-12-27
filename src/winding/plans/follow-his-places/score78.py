"""The answers of follow_sheet.py at Abd Elilah's places against his fibre list: python3 score78.py OUT_FOLDER [OUT_FOLDER ...] > follow-referee-his-places.json
Reads places78.csv, places_fibres_through_P.csv and AnonymousCat's transfer_calls.csv from this folder."""
import collections, csv, json, sys
from pathlib import Path
import numpy as np

rd = lambda f: list(csv.DictReader(open(f))); key = {(r["scroll"], r["place"]): r for r in rd("places_fibres_through_P.csv")}
cat = {(r["scroll"], r["place"]): r["fixed"] for r in rd("transfer_calls.csv")}; says = {}
for f in map(Path, sys.argv[1:]):
    for r in rd(f / "answers.csv"): says[f.name.split("_")[0], r["place"]] = r
rows = []
for r in rd("places78.csv"):
    k = r["scroll"], r["place"]; got, right, his = says.get(k, {"goes_with": "none", "um_from_the_sheet": "stopped"}), key[k]["fibre_runs_from_P_to"], cat[k]
    judge = lambda a: "none" if a == "none" else "right" if a == right else "wrong"
    his = {"none": "none"}.get(his, "Abd Elilah" if "spiral" in his or "Abd" in his else "AndreasHad04")
    rows.append({"scroll": k[0], "place": k[1], "fibres": key[k]["fibres"], "right": right, "goes with": got["goes_with"], "um from the sheet": got["um_from_the_sheet"], "answer": judge(got["goes_with"]), "AnonymousCat": judge(his)})


def count(q, field="answer"):
    return {n: sum(r[field] == n for r in q) for n in ("right", "wrong", "none")}


def share(q):
    c = count(q); return c["right"] / max(c["right"] + c["wrong"], 1)


by = collections.defaultdict(list)
for r in rows: by[r["fibres"]].append(r)
groups, rng = list(by.values()), np.random.default_rng(0)  # places on the same fibre are drawn together
draws = [share([r for i in rng.integers(len(groups), size=len(groups)) for r in groups[i]]) for _ in range(10_000)]
both = [r for r in rows if "none" not in (r["answer"], r["AnonymousCat"])]
out = {"all": count(rows), "right when it answers": [round(float(v), 3) for v in (share(rows), *np.percentile(draws, (2.5, 97.5)))], "claim, 80% or more": share(rows) >= 0.8}
for f in ("scroll", "right"):
    for v in sorted({r[f] for r in rows}): out[f"{'fibre lies on ' if f == 'right' else ''}{v}"] = count([r for r in rows if r[f] == v])
out["AnonymousCat's fixed view"] = count(rows, "AnonymousCat")
out["both answer and name the same"] = count([r for r in both if r["answer"] == r["AnonymousCat"]]); out["both answer and differ, OneSheet"] = count([r for r in both if r["answer"] != r["AnonymousCat"]])
out["OneSheet, and AnonymousCat where it gives none"] = count([r | {"answer": r["AnonymousCat"] if r["answer"] == "none" else r["answer"]} for r in rows])
print(json.dumps({"summary": out, "places": rows}, indent=1))
