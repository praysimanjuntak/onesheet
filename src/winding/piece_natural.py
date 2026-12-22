"""Score whole output components, not nearby markers or isolated edge removals."""

import argparse
import json
from pathlib import Path

import numpy as np

from cuts import INDEX, PACK, PATCHES, read_scores
from piece_score import DEV, PROTOCOL, choice, measure, proposals, report, summarize
from pieces import footprint
from slip_field import PLAN
from sources import digest


def natural_pairs(base, events, clean):
    """Near and far sides of an annotated switch and eight-step negative windows."""
    pairs = []
    for event in events:
        for t in event["transitions"]:
            (i, j), (x, y) = sorted((t["rc_a"], t["rc_b"]))
            dr, dc = (0, 1) if i == x else (1, 0)
            i, j, x, y = i - 4 * dr, j - 4 * dc, x + 4 * dr, y + 4 * dc
            if (
                i >= 0
                and j >= 0
                and x < base.shape[0]
                and y < base.shape[1]
                and base[i : x + 1, j : y + 1].all()
            ):
                pairs.append((i * base.shape[1] + j, x * base.shape[1] + y))
    positive = len(pairs)
    for run in clean:
        (i, j), (x, y) = run.rc0, run.rc1
        dr, dc = (0, 1) if i == x else (1, 0)
        stride = dr * base.shape[1] + dc
        line = base[i : x + 1, j : y + 1].ravel()
        if len(line) >= 9:
            starts = np.flatnonzero(
                np.lib.stride_tricks.sliding_window_view(line, 9).all(1)
            )
            a = i * base.shape[1] + j + starts * stride
            pairs.extend(zip(a, a + 8 * stride))
    a, b = np.asarray(pairs, dtype=np.int64).reshape(-1, 2).T
    return a, b, np.arange(len(a)) < positive


def pick(summary, settings):
    def key(rule):
        a = summary[f"grow{rule[0]}-{rule[1]}"]
        return a["bad_removed"], a["good_joined"], a["quads"], rule

    base = summary["raw"]
    viable = [
        s
        for s in settings
        if key(s)[1] * 10 >= 9 * base["good"] and key(s)[2] * 10 >= 9 * base["quads"]
    ]
    return max(viable, key=key) if viable else (10, 19), bool(viable)


def score(subset, settings, restoration=()):
    from tools.switchbench_kit.corpus import load_benchmark
    from tools.switchbench_kit.scoring import cap_selection

    bench = load_benchmark(
        PATCHES.parent / "results/switchbench_natural_v1_events.json", PATCHES
    )
    if (
        bench.geometry_check != "match"
        or bench.sha256 != json.loads(PLAN.read_text())["corpus_sha256"]
        or digest(PACK) != json.loads(INDEX.read_text())["sha256"]
    ):
        raise ValueError("unexpected corpus, surface or score map")
    indices = cap_selection(bench, 3, 20260925)
    records = {}
    with np.load(PACK) as pack:
        for patch in bench.patches:
            events = [
                bench.raw["events"][e.index]
                for e in bench.events[patch]
                if e.index in indices
            ]
            clean = [r for r in bench.negatives[patch] if r.status == "confirmed"]
            split = {e["subset"] for e in events} | {
                bench.raw["negatives"][r.index]["subset"] for r in clean
            }
            if split != {subset}:
                continue
            base = footprint(bench.geometry[patch])
            valid, maps = read_scores(pack, patch)
            pairs = natural_pairs(base, events, clean)
            records[patch] = measure(
                proposals(base, valid, maps, settings, restoration),
                pairs,
                base if restoration else None,
            )
    if len(records) != (75 if subset == "v0" else 162):
        raise ValueError("patch split changed")
    return records


def main(subset):
    dev = subset == "v0"
    settings = (
        [(i, j) for i in (6, 8, 10) for j in (10, 12, 14, 16, 19) if i < j]
        if dev
        else [choice()]
    )
    records = score(subset, settings)
    result = {"protocol_sha256": digest(PROTOCOL), "subset": subset}
    if dev:
        rule, result["viable"] = pick(summarize(list(records.values())), settings)
    else:
        rule = settings[0]
        result["dev_sha256"] = digest(DEV)
    result["rule"] = rule
    result.update(report(records, rule))
    target = DEV if dev else Path("results/pieces-new.json")
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(subset, rule, result.get("viable"), result["patches_with_bad"])
    for name, r in result["methods"].items():
        print(
            name,
            "quads",
            r["quads"],
            r["retained_area"],
            "clean",
            r["retained_good"],
            "blocked",
            r["bad_removed"],
            "/",
            r["bad"],
            "separated",
            r["bad_separated"],
            "expected",
            r["chance_removed"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subset", choices=("v0", "new"))
    main(parser.parse_args().subset)
