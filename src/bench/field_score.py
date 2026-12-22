"""Offline replay of the three CPU readers on full, and on non-Mini-context, support."""

import csv
import hashlib
import json

import numpy as np

from bench import score
from bench_onnx import recall_counts
from bench_precision import verify
from field import HOME, METHODS, PLAN, RESULTS, cases, reference, regions, separate


def measures(truth, values, threshold=None):
    if (
        values.dtype != np.float32
        or values.shape != truth.shape
        or not (values.min() >= 0 and values.max() <= 1)
    ):
        raise ValueError(
            "expected finite float32 probabilities on the reference support"
        )
    positive = truth == 2
    raw = recall_counts(positive, values)
    if threshold is None:
        threshold = raw["threshold"]
    fixed = values >= threshold
    tp = int(np.count_nonzero(fixed & positive))
    rates = score(truth, np.rint(values.astype("f8") * 65535).astype("u2"))
    return {
        **rates,
        **raw,
        "fp32_threshold": threshold,
        "fixed_tp": tp,
        "fixed_fp": int(fixed.sum()) - tp,
    }


def compare(truth, predictions, methods=METHODS):
    baseline = None
    for method, v in zip(methods, predictions, strict=True):
        row = measures(truth, v, baseline["threshold"] if baseline else None)
        if baseline is None:
            baseline = row
        yield {
            "method": method,
            **row,
            **{
                k + "_delta": row[k] - baseline[k]
                for k in ("ap", "auc", "fpr", "tp", "fp", "fixed_tp", "fixed_fp")
            },
        }


def average(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def summary(rows, view_map, methods=METHODS):
    # Take absolute differences BEFORE averaging; gains on one view cannot erase losses elsewhere.
    keyed = {(r["sid"], r["method"]): r for r in rows}
    if len(keyed) != len(rows) or keyed.keys() != {
        (sid, m) for sid in view_map for m in methods
    }:
        raise ValueError("duplicate or missing field result")
    obj = {}
    for name in dict.fromkeys(view_map.values()):
        obj[name] = {}
        for method in methods:
            subset = [keyed[sid, method] for sid, v in view_map.items() if v == name]
            obj[name][method] = average(
                [
                    {
                        **{
                            k: r[k]
                            for k in ("ap", "auc", "fpr", "ap_delta", "fpr_delta")
                        },
                        "abs_ap": abs(r["ap_delta"]),
                        "abs_fpr": abs(r["fpr_delta"]),
                    }
                    for r in subset
                ]
            )
    return {
        "scrolls": obj,
        "equal_scroll": {m: average([o[m] for o in obj.values()]) for m in methods},
    }


def verdict(groups):
    overall = {}
    for subset, models in groups.items():
        overall[subset] = {
            m: average([d["equal_scroll"][m] for d in models.values()]) for m in METHODS
        }
    full = overall["full"]
    guard = overall["outside_mini"]
    improved = [
        name
        for name, m in groups["full"].items()
        if m["equal_scroll"]["dynconv"]["abs_ap"]
        < m["equal_scroll"]["static"]["abs_ap"]
    ]
    checks = {
        "full_ap": full["dynconv"]["abs_ap"] < full["static"]["abs_ap"],
        "full_fpr": full["dynconv"]["abs_fpr"] < full["static"]["abs_fpr"],
        "four_readers": len(improved) >= 4,
        "outside_mini_ap": guard["dynconv"]["abs_ap"] < guard["static"]["abs_ap"],
    }
    return {
        "passes": all(checks.values()),
        "criteria": checks,
        "readers_closer_in_ap": improved,
        "overall": overall,
    }


def scores(name, sid, n):
    info = json.loads((RESULTS / f"field-{name}.json").read_text())
    if info["reader"] != name or info["arms"] != list(METHODS):
        raise ValueError("wrong reader or method order")
    path = HOME / name / (sid + ".npy")
    verify(path, info["scores"][sid])
    a = np.load(path, mmap_mode="r")
    if a.shape != (len(METHODS), n):
        raise ValueError("wrong number of supervised scores")
    return a


def save(name, rows, results):
    with (RESULTS / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (RESULTS / (name + ".json")).write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


def main():
    data = list(cases())
    coverage = {}
    rows = []
    for c, mini in data:
        sid = c["sid"]
        label = reference(c)
        keep = label != 0
        outside = separate(keep, mini)[keep]
        truth = label[keep]
        reduced = truth[outside]
        coverage[sid] = {
            "scroll": c["scroll"],
            "tiles": sum(1 for _ in regions(keep)),
            "full": len(truth),
            "outside_mini": len(reduced),
            "guard_sha256": hashlib.sha256(outside).hexdigest(),
        }
        for name in PLAN["dynconv"]:
            pred = scores(name, sid, len(truth))
            for subset, y in [("full", truth), ("outside_mini", reduced)]:
                if not len(y):
                    continue
                ink = int((y == 2).sum())
                values = pred if subset == "full" else pred[:, outside]
                for row in compare(y, values):
                    rows.append(
                        {
                            "subset": subset,
                            "reader": name,
                            "sid": sid,
                            "scroll": c["scroll"],
                            "support": len(y),
                            "ink": ink,
                            **row,
                        }
                    )
        print(sid, len(truth), len(reduced), flush=True)
    groups = {}
    for subset in ("full", "outside_mini"):
        views = {sid: c["scroll"] for sid, c in coverage.items() if c[subset]}
        groups[subset] = {
            name: summary(
                [r for r in rows if r["reader"] == name and r["subset"] == subset],
                views,
            )
            for name in PLAN["dynconv"]
        }
    matched = {sid: r["scroll"] for sid, r in coverage.items() if r["outside_mini"]}
    groups["same_seven_full"] = {
        name: summary(
            [
                r
                for r in rows
                if r["reader"] == name and r["subset"] == "full" and r["sid"] in matched
            ],
            matched,
        )
        for name in PLAN["dynconv"]
    }
    decision = verdict(groups)
    worst = min(
        (r for r in rows if r["method"] == "static" and r["subset"] == "full"),
        key=lambda r: r["ap_delta"],
    )
    save(
        "field",
        rows,
        {**decision, "worst_static": worst, "coverage": coverage, "results": groups},
    )
    print(decision)


if __name__ == "__main__":
    main()
