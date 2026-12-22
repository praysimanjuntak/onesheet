"""Count lost, separated and still joined pairs in delivered vertex labels."""

import json
from pathlib import Path

import numpy as np

from pieces import endpoints, quad_mask, restore, select, tiled

PROTOCOL = Path(__file__).with_name("pieces_protocol.json")
DEV = Path("results/pieces-dev.json")


def proposals(base, valid, maps, settings, restoration=()):
    yield "raw", base
    yield "tiles32", tiled(base)
    available = base & valid
    values = endpoints(maps)
    for t in (19, 12, 10):
        yield f"direct{t}", select(available, values, t, t)
    for weak, strong in settings:
        yield f"grow{weak}-{strong}", select(available, values, weak, strong)
    for weak, strong in restoration:
        cores = select(available, values, weak, strong)
        yield f"restore{weak}-{strong}", restore(available, maps, cores, strong)


def outcomes(labels, a, b, bad):
    """Compare endpoints through the whole crop, including paths around the edges."""
    i, j = labels.ravel()[a], labels.ravel()[b]
    kept = (i != 0) & (j != 0)
    same = kept & (i == j)
    split = kept & ~same
    both = (i == 0) & (j == 0)
    out = {}
    for name, mask in [("bad", bad), ("good", ~bad)]:
        out[name] = int(mask.sum())
        out[name + "_joined"] = int(same[mask].sum())
        out[name + "_separated"] = int(split[mask].sum())
        out[name + "_both_lost"] = int(both[mask].sum())
    # Preserve the number of contradictory intervals in each orientation of this chart/mesh.
    row = b - a < labels.shape[1]
    out["chance_removed"] = sum(
        int(bad[m].sum()) * (1 - float(same[m].mean())) for m in (row, ~row) if m.any()
    )
    return out


def shifted(base, labels, a, b, bad):
    """Expected conflicts removed by this exact mask at arbitrary eligible positions."""
    removed = 0.0
    gaps, counts = np.unique((b - a)[bad], return_counts=True)
    for gap, n in zip(gaps, counts):
        vertical = gap >= base.shape[1]
        ok, ids = (base.T, labels.T) if vertical else (base, labels)
        d = int(gap // base.shape[1] if vertical else gap)
        windows = np.lib.stride_tricks.sliding_window_view(ok, d + 1, axis=1).all(-1)
        kept = (ids[:, :-d] > 0) & (ids[:, :-d] == ids[:, d:])
        removed += int(n) * (1 - float(kept[windows].mean()))
    return removed


def measure(variants, pairs, base=None):
    """Keep complete area and piece counts, even where no reference is available."""
    result = {}
    for key, labels in variants:
        row = {
            "quads": int(quad_mask(labels).sum()),
            "pieces": int(labels.max()),
            **outcomes(labels, *pairs),
        }
        if base is not None:
            row["shifted_removed"] = shifted(base, labels, *pairs)
        result[key] = row
    return result


def combine(rows):
    return {k: sum(x[k] for x in rows) for k in rows[0]}


def summarize(rows):
    area = sum(x["raw"]["quads"] for x in rows)
    summary = {}
    for key in rows[0]:
        vals = combine([x[key] for x in rows])
        summary[key] = vals
        vals["chance_removed"] = round(vals["chance_removed"], 3)
        if "shifted_removed" in vals:
            vals["shifted_removed"] = round(vals["shifted_removed"], 3)
        vals["retained_area"] = round(vals["quads"] / area, 6) if area else None
        vals["bad_removed"] = vals["bad"] - vals["bad_joined"]
        vals["retained_good"] = (
            round(vals["good_joined"] / vals["good"], 6) if vals["good"] else None
        )
    return summary


def comparison(records, chosen, reference):
    """Intervals for extra contradictions removed and extra good pairs retained, in pp."""
    groups = {}
    for name, row in records.items():
        a, b = row[chosen], row[reference]
        v = [
            b["bad_joined"] - a["bad_joined"],
            a["bad"],
            a["good_joined"] - b["good_joined"],
            a["good"],
        ]
        group = name.split("_region_")[0]
        groups.setdefault(group, np.zeros(4, np.int64))[:] += v
    vals = np.array(list(groups.values()))
    result = {}
    for col, label in ((0, "bad_removed_pp"), (2, "good_kept_pp")):
        x = vals[vals[:, col + 1] > 0, col : col + 2]
        if not len(x):
            continue
        rng = np.random.default_rng(2212)
        draws = []
        for _ in range(40):
            sel = rng.integers(len(x), size=(250, len(x)))
            a, b = x[sel].sum(1).T
            draws.append(100 * a / b)
        result[label] = {
            "lineages": len(x),
            "delta": round(float(100 * x[:, 0].sum() / x[:, 1].sum()), 4),
            "interval": np.round(
                np.percentile(np.concatenate(draws), [2.5, 97.5]), 4
            ).tolist(),
        }
    return result


def report(records, rule, method="grow", matched=None):
    rows = list(records.values())
    key = f"{method}{rule[0]}-{rule[1]}"
    summary = summarize(rows)
    controls = ["direct19", "direct12", "direct10", "tiles32"]
    if matched and f"direct{matched}" not in controls:
        controls.append(f"direct{matched}")
    if method == "restore":
        controls.extend(x for x in summary if x.startswith("grow"))
    return {
        "patches": len(rows),
        "patches_with_bad": sum(bool(x["raw"]["bad"]) for x in rows),
        "patches_with_good": sum(bool(x["raw"]["good"]) for x in rows),
        "methods": summary,
        "paired_vs": {ref: comparison(records, key, ref) for ref in controls},
    }


def choice():
    return json.loads(DEV.read_text())["rule"]
