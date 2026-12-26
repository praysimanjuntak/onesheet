"""Does the winding count of link_windings.py find the unchecked PHercParis4 traces that jump? Plan: plans/traces-count.md

traces_count.py HEALTH.csv OUT.json NAME=COUNT.csv,JUDGE.json ...
COUNT: patch, agree, seen, vertices. JUDGE: rows of name, weight, share of wrong pairs, size by a fit that never saw them.
"""

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

CLEAN, VOTES, HEALTHY, SEEN, BAD = 0.95, 30, 0.8, 0.7, 0.05


def table(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def auc(score, bad):
    """Chance that a bad trace scores higher than a good one, ties count half."""
    _, place, count = np.unique(score, return_inverse=True, return_counts=True)
    rank = (np.cumsum(count) - (count - 1) / 2)[place]
    n = bad.sum()
    return float((rank[bad].sum() - n * (n + 1) / 2) / (n * (~bad).sum()))


def score(counted, judged, health):
    rows = []
    for r in counted:
        if r["patch"] in judged:
            seen, vertices = int(r["seen"]), int(r["vertices"])
            trace = re.sub(r"-piece_\d+$", "", r["patch"])
            share = seen / max(1, vertices)
            row = float(r["agree"]), seen, share, health[trace]
            rows.append((*judged[r["patch"]], *row))
    weight, wrong, size, agree, seen, share, whole = np.array(rows, float).T
    draw = np.random.default_rng(1).integers(len(rows), size=(2000, len(rows)))

    def mean(k, pick=slice(None)):
        w = weight[pick] * k[pick]
        return (w * wrong[pick]).sum(-1) / w.sum(-1)

    def group(k):
        span = np.percentile(mean(k, draw), [2.5, 97.5])
        return {
            "traces": int(k.sum()),
            "area": float(size[k].sum() / size.sum()),
            "wrong pairs": [float(mean(k)), *span.tolist()],
        }

    clear, healthy, bad = (
        (agree >= CLEAN) & (seen >= VOTES),
        whole >= HEALTHY,
        wrong > BAD,
    )
    dense, thin = clear & (share >= SEEN), clear & (share < SEEN)
    areas = {"count": auc(-agree, bad), "health": auc(-whole, bad)}
    gain = mean(clear & healthy, draw) - mean(healthy, draw)
    gain = np.percentile(gain, [2.5, 97.5]).tolist()
    return {
        "all": group(np.ones(len(rows), bool)),
        "pass the count": group(clear),
        "left out": group(~clear),
        "healthy": group(healthy),
        "healthy and pass the count": group(clear & healthy),
        "pass, a track under 70% of the points or more": group(dense),
        "pass, under fewer": group(thin),
        "all three": group(dense & healthy),
        "AUC for more than 5% wrong pairs": areas,
        "healthy and count minus healthy, 95% interval": gain,
        "claims": [
            areas["count"] > areas["health"],
            gain[1] < 0,
            bool(mean(dense) <= mean(thin) * 2 / 3),
        ],
    }


def main(health, out, *windows):
    known = {r["trace"]: float(r["health"]) for r in table(health)}
    result = {}
    for window in windows:
        name, files = window.split("=", 1)
        counted, judge = files.split(",")
        judged = {r[0]: r[1:4] for r in json.loads(Path(judge).read_text())["rows"]}
        result[name] = score(table(counted), judged, known)
        print(f"\n{name}")
        for k, v in result[name].items():
            if "traces" in v:
                p = "{:6.1%} ({:.1%} to {:.1%})".format(*v["wrong pairs"])
                v = f"{v['traces']:6d} {v['area']:5.0%} {p}"
            print(f"  {k:46s}", v)
    Path(out).write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
