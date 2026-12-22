"""Expected interruption of annotated intervals at matched patch, direction and local budget."""

import json
from math import comb
from pathlib import Path

import numpy as np

from cuts import INDEX, PACK, PATCHES, read_scores
from slip_score import section
from sources import digest

PROTOCOL = Path(__file__).with_name("cut_control_protocol.json")


def tiles(available, cut, side):
    i, j = np.ogrid[: available.shape[0], : available.shape[1]]
    group = i // side * ((available.shape[1] + side - 1) // side) + j // side
    total = np.bincount(group[available], minlength=int(group.max()) + 1)
    used = np.bincount(group[available & cut], minlength=len(total))
    return np.where(available, group, -1), total, used


def interrupted(groups, total, used):
    if np.any(groups < 0):
        return 1.0
    keep = 1.0
    keys, counts = np.unique(groups, return_counts=True)
    for key, m in zip(keys, counts):
        n, k = int(total[key]), int(used[key])
        keep *= comb(n - int(m), k) / comb(n, k)
    return 1.0 - keep


def main():
    from tools.switchbench_kit.corpus import load_benchmark
    from tools.switchbench_kit.scoring import cap_selection

    plan = json.loads(PROTOCOL.read_text())
    manifest = json.loads(INDEX.read_text())
    if digest(PACK) != manifest["sha256"] or manifest["threshold"] != plan["cutoff"]:
        raise ValueError("unexpected public cut map")
    bench = load_benchmark(
        PATCHES.parent / "results/switchbench_natural_v1_events.json", PATCHES
    )
    if bench.geometry_check != "match":
        raise ValueError("changed patch geometry")
    counted = cap_selection(bench, 3, 20260925)
    result = {"protocol_sha256": digest(PROTOCOL), "cuts": 0, "available_edges": 0}
    rows = []
    with np.load(PACK) as pack:
        for name in bench.patches:
            valid, scores = read_scores(pack, name)
            available = [valid[:, :-1] & valid[:, 1:], valid[:-1] & valid[1:]]
            cuts = [s >= plan["cutoff"] for s in scores]
            buckets = [tiles(v, c, plan["tile"]) for v, c in zip(available, cuts)]
            result["available_edges"] += sum(int(v.sum()) for v in available)
            result["cuts"] += sum(int(c.sum()) for c in cuts)
            queries = []
            for event in bench.events[name]:
                if event.index in counted:
                    meta = bench.raw["events"][event.index]
                    queries.extend(
                        (meta["subset"], "switch", t["rc_a"], t["rc_b"])
                        for t in meta["transitions"]
                    )
            for run in bench.negatives[name]:
                if run.status == "confirmed":
                    queries.append(
                        (
                            bench.raw["negatives"][run.index]["subset"],
                            "clean",
                            run.rc0,
                            run.rc1,
                        )
                    )
            for subset, kind, a, b in queries:
                group = section([q[0] for q in buckets], a, b)
                _, total, used = buckets[int(a[0] != b[0])]
                missing = bool((group < 0).any())
                actual = bool(section(cuts, a, b).any()) or missing
                rows.append(
                    (subset, kind, missing, actual, interrupted(group, total, used))
                )
    for subset in ("pooled", "new"):
        result[subset] = {}
        for kind in ("switch", "clean"):
            r = [
                q
                for q in rows
                if q[1] == kind and (subset == "pooled" or q[0] == subset)
            ]
            result[subset][kind] = {
                "intervals": len(r),
                "missing": sum(q[2] for q in r),
                "cut": sum(q[3] for q in r),
                "uniform_expectation": round(sum(q[4] for q in r), 3),
            }
    print(result)
    Path("results/cut-control.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
