"""Do OneSheet and sheet-guard find different switches at a matched false-alarm count?"""

import json
from pathlib import Path

from bridge import HOME
from slip import alarms
from slip_followup import group
from slip_score import load
from sources import digest, fetch

PROTOCOL = Path(__file__).with_name("union_protocol.json")


def merge(first, second):
    return {
        k: first.get(k, []) + second.get(k, [])
        for k in dict.fromkeys([*first, *second])
    }


def table(a, b, strata):
    """Counted events hit by [both, only a, only b, neither], by switch type."""
    out = {}
    for x, y in zip(a["events"], b["events"], strict=True):
        if x["event_index"] != y["event_index"]:
            raise ValueError("event order differs")
        if x["counted"]:
            kind = strata.get(x["patch"] + "|" + ",".join(map(str, x["xyz"])), "other")
            row = out.setdefault(kind, [0, 0, 0, 0])
            row[2 * (not x["hit"]) + (not y["hit"])] += 1
    return out


def main():
    from tools.switchbench_kit.alarms import from_xyz
    from tools.switchbench_kit.scoring import score

    plan = json.loads(PROTOCOL.read_text())
    root = HOME / "switch"
    bench, _, maps = load()
    strata = json.loads(
        (root / "results/switchbench_natural_v1_leaderboard/strata_sf.json").read_text()
    )
    released = root / "alarms-19.json"
    if digest(released) != plan["onesheet_sha256"]:
        raise ValueError("not the released OneSheet markers")
    ours = json.loads(released.read_text())
    subsets = {
        "pooled": set(bench.patches),
        "new": {
            e["patch"]
            for t in ("events", "negatives")
            for e in bench.raw[t]
            if e["subset"] == "new" and e["status"] == "confirmed"
        },
    }

    def run(markers, **kw):
        return score(bench, from_xyz(bench, markers), **kw)

    def false(result):
        return sum(r["false_alarms"] for r in result["patches"])

    alone = run(ours)
    result = {
        "protocol_sha256": digest(PROTOCOL),
        "onesheet": {k: group(alone, v, None, strata) for k, v in subsets.items()},
    }
    grid = {}
    for name in ("ct_geometry", "ct_only"):
        file, sha = plan[name]
        path = fetch(plan["sheet_guard"] + file, root / file, sha)
        theirs = json.loads(path.read_text())["alarms"]
        guard = run(theirs)
        both, swapped = run(merge(ours, theirs)), run(merge(theirs, ours))
        budget = min(false(both), false(swapped))
        for step in range(80, 191):
            if step not in grid:
                markers = {
                    k: alarms(bench.geometry[k], v, step / 10).tolist()
                    for k, v in maps.items()
                }
                grid[step] = run(markers)
            if false(grid[step]) <= budget:
                break
        control = grid[step]
        base = {r["patch"]: r for r in control["patches"]}
        result[name] = {
            "sheet_guard": {
                k: group(guard, v, None, strata) for k, v in subsets.items()
            },
            "both_onlyonesheet_onlyguard_neither": table(alone, guard, strata),
            "union": {k: group(both, v, base, strata) for k, v in subsets.items()},
            "union_false_alarms_by_order": [false(both), false(swapped)],
            "loosened_cutoff": step / 10,
            "loosened": {
                k: group(control, v, None, strata) for k, v in subsets.items()
            },
        }
        print(name, json.dumps(result[name], indent=1), flush=True)
    pooled, new = (
        result["ct_geometry"]["union"][k]["delta_and_patch_interval"]["recall_pp"]
        for k in ("pooled", "new")
    )
    result["recommend_both"] = pooled[1] > 0 and new[0] > 0
    Path("results/union.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print("recommend both:", result["recommend_both"])


if __name__ == "__main__":
    main()
