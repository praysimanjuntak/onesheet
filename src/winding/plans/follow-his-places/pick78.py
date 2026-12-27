"""The places of Abd Elilah's fibre list that follow_sheet.py has not seen: python3 pick78.py hundred.csv > places78.csv
Reads places_fibres_through_P.csv, PHerc0139_all_places.csv and PHerc1451_all_places.csv from this folder (his page)."""
import csv, collections, sys
rd = lambda f: list(csv.DictReader(open(f)))


def places(f):
    d = collections.defaultdict(dict)
    for r in rd(f): d[r["place"]][r["mark"]] = tuple(float(r[c]) for c in "zyx")
    return d


both = ("AndreasHad04", "Abd Elilah"); seen = {tuple(d[m] for m in both) for d in places(sys.argv[1]).values()}
lists = {s: places(f"{s}_all_places.csv") for s in ("PHerc0139", "PHerc1451")}; out = csv.writer(sys.stdout, lineterminator="\n"); out.writerow(["scroll", "place"])
for r in rd("places_fibres_through_P.csv"):  # left out: the hundred's marks, and the twenty of PHerc1451 that it ran before
    if tuple(lists[r["scroll"]][r["place"]][m] for m in both) not in seen and not (r["scroll"] == "PHerc1451" and int(r["place"]) <= 20): out.writerow([r["scroll"], r["place"]])
