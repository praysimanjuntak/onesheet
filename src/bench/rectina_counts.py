"""Score any target recall without downloading models, CT, or spatial ink predictions."""

import argparse
import csv
import json

import numpy as np

from bench import metrics
from bench_precision import verify
from field import RESULTS, cases, reference, separate
from field_score import save
from rectina import HOME, METHODS, PLAN, PROTOCOL

COUNTS = RESULTS / "rectina-counts.npz"
BUDGETS = (0.01, 0.02, 0.04, 0.08)


def counts(y, p):
    if p.dtype == np.uint16:
        bins = p.astype("i4")
    else:
        bins = np.rint(p.astype("f8") * 65535).astype("i4")
    bins[y == 2] += 65536
    return np.bincount(bins, minlength=131072).reshape(2, -1).astype("u4")


def build():
    data = {}
    for name, spec in PLAN["models"].items():
        report = json.loads((RESULTS / f"rectina-{name}.json").read_text())
        verify(PROTOCOL, report["protocol_sha256"])
        for c, mini in cases():
            sid = c["sid"]
            path = HOME / name / f"{sid}.npy"
            verify(path, report["views"][sid]["sha256"])
            pred = np.load(path, mmap_mode="r")
            label = reference(c)
            keep = label != 0
            y = label[keep]
            outside = separate(keep, mini, spec["size"])[keep]
            for subset, mask in (("full", slice(None)), ("outside_mini", outside)):
                truth = y[mask]
                if not ((truth == 1).any() and (truth == 2).any()):
                    continue
                data[f"{name}/{subset}/{sid}"] = np.stack(
                    [counts(truth, p[mask]) for p in pred]
                )
    np.savez_compressed(COUNTS, **data)


def at_recall(hist, recall):
    """Use complete tied bins, even when the last bin crosses the target."""
    if not 0 < recall <= 1:
        raise ValueError("recall must be in (0, 1]")
    blank, ink = hist[:, ::-1].cumsum(axis=1)
    i = ink.searchsorted(recall * ink[-1])
    return blank[i] / blank[-1]


def curve(hist):
    """Columns k call the top k bins, starting with no calls."""
    total = hist[:, ::-1].cumsum(axis=1)
    return np.pad(total / total[:, -1:], ((0, 0), (1, 0)))


def cutoff(blank, target):
    return int(blank.searchsorted(target, side="right") - 1)


def transfer(curves, views, target):
    scrolls = {}
    for obj in dict.fromkeys(views.values()):
        scrolls[obj] = np.mean(
            [curves[sid][0] for sid, v in views.items() if v == obj], axis=0
        )
    frozen = {
        obj: cutoff(
            np.mean([v for key, v in scrolls.items() if key != obj], axis=0), target
        )
        for obj in scrolls
    }
    for sid, obj in views.items():
        blank, ink = curves[sid]
        local = cutoff(blank, target)
        k = frozen[obj]
        yield {
            "scroll": obj,
            "sid": sid,
            "budget": target,
            "local_recall": ink[local],
            "local_fpr": blank[local],
            "other_scrolls_threshold_u16": len(blank) - 1 - k,
            "transfer_recall": ink[k],
            "transfer_fpr": blank[k],
        }


def budgets():
    views = {c["sid"]: c["scroll"] for c, _ in cases()}
    records, report = [], {}
    methods = {}
    with np.load(COUNTS) as data:
        for name in PLAN["models"]:
            for i, precision in enumerate(METHODS):
                methods[f"{name}_{precision}"] = {
                    sid: curve(data[f"{name}/full/{sid}"][i]) for sid in views
                }
    for name in ("reader_v3", "m6"):
        base = RESULTS / f"placement-{name}"
        check = {
            r["sid"]: r
            for r in json.loads(base.with_suffix(".json").read_text())["views"]
        }
        matched = {}
        with np.load(base.with_suffix(".npz")) as data:
            for sid in views:
                hist = data[sid]
                if any(
                    abs(check[sid][m] - v) > 1e-12 for m, v in metrics(hist).items()
                ):
                    raise ValueError(f"wrong matched counts for {name}: {sid}")
                matched[sid] = curve(hist)
        methods[f"{name}_matched"] = matched
    for name, curves in methods.items():
        report[name] = {}
        for target in BUDGETS:
            rows = list(transfer(curves, views, target))
            records.extend({"method": name, **r} for r in rows)
            report[name][str(target)] = {
                k: float(
                    np.mean(
                        [
                            np.mean([r[k] for r in rows if r["scroll"] == obj])
                            for obj in dict.fromkeys(views.values())
                        ]
                    )
                )
                for k in (
                    "local_recall",
                    "local_fpr",
                    "transfer_recall",
                    "transfer_fpr",
                )
            }
        print(
            name,
            "recall at 1/2/4/8% per view:",
            *(f"{r['local_recall']:.2%}" for r in report[name].values()),
        )
    save("rectina-budgets", records, report)


def review(recall):
    with (RESULTS / "rectina.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    by_key = {(r["reader"], r["subset"], r["sid"], r["method"]): r for r in rows}
    views = {c["sid"]: c["scroll"] for c, _ in cases()}
    seen = set()
    print(
        "model subset scroll view   FP32_FPR INT8_FPR  (recall >= %.2f%%)"
        % (100 * recall)
    )
    with np.load(COUNTS) as data:
        for key in data.files:
            name, subset, sid = key.split("/")
            rates = []
            for method, hist in zip(METHODS, data[key], strict=True):
                k = (name, subset, sid, method)
                r = by_key[k]
                stats = metrics(hist)
                if (
                    int(hist.sum()) != int(r["support"])
                    or int(hist[1].sum()) != int(r["ink"])
                    or any(abs(float(r[m]) - v) > 1e-12 for m, v in stats.items())
                ):
                    raise ValueError(f"inconsistent count table: {k}")
                rates.append(at_recall(hist, recall))
                seen.add(k)
            print(name, subset, views[sid], sid, *(f"{r:.4%}" for r in rates))
    if len(seen) != len(rows) or seen != set(by_key):
        raise ValueError("missing or repeated comparison")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--build", action="store_true", help="rebuild from local predictions"
    )
    cli.add_argument("--recall", type=float, default=0.8)
    cli.add_argument(
        "--budgets",
        action="store_true",
        help="test 1/2/4/8%% non-ink budgets and cross-scroll thresholds",
    )
    args = cli.parse_args()
    if args.build:
        build()
    if args.budgets:
        budgets()
    else:
        review(args.recall)
