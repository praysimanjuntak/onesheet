"""Mark a fixed share of each view instead of using a score threshold from other scrolls."""

import json
from pathlib import Path

import numpy as np

from bench import ROOT
from bench_precision import verify
from field import RESULTS, cases, reference
from rectina_counts import counts, curve, cutoff, transfer

PROTOCOL = Path(__file__).with_name("share_protocol.json")
GRID = np.arange(10001) / 10000


def marked(population):
    """Share of the population called by the top k score bins, k = 0..65536."""
    total = population[::-1].cumsum(dtype="i8")
    return np.r_[0, total] / total[-1]


def arms(specs):
    """Per view: labelled [class, score] counts and the population that defines the share."""
    out = {"m6_labelled": {}, "reader_v3_full": {}, "argus_v3_full": {}}
    with np.load(RESULTS / "placement-m6.npz") as data:
        for c in specs:
            out["m6_labelled"][c["sid"]] = data[c["sid"]], data[c["sid"]].sum(0)
    for c in specs:
        sid = c["sid"]
        label = reference(c)
        for arm, path, sha in (
            ("reader_v3_full", ROOT / "stock" / f"{sid}.npy", c["stock_sha256"]),
            (
                "argus_v3_full",
                Path(f"data/duet/argus/maps/{sid}-base.npy"),
                c["argus_sha256"],
            ),
        ):
            verify(path, sha)
            scores = np.load(path)
            keep = (label > 0) & (scores > 0)
            if keep.sum() != c["n"]:
                raise ValueError(f"labelled position without a score: {sid}")
            out[arm][sid] = (
                counts(label[keep], scores[keep]),
                np.bincount(scores[scores > 0], minlength=65536),
            )
    return out


def by_scroll(values, views, skip=None):
    """Average views within a scroll, then scrolls equally."""
    return np.mean(
        [
            np.mean([values[s] for s, o in views.items() if o == obj], axis=0)
            for obj in dict.fromkeys(views.values())
            if obj != skip
        ],
        axis=0,
    )


def miss(rate, target, n):
    rate = max(rate, 1 / n)
    return float(max(rate / target, target / rate))


def shares(curves, population, views, target):
    """Learn the share on the other scrolls, then call whole score bins within it."""
    at = {
        s: marked(p).searchsorted(GRID, side="right") - 1 for s, p in population.items()
    }
    rates = {s: curves[s][0][at[s]] for s in views}
    for sid, obj in views.items():
        allowed = by_scroll(rates, views, skip=obj) <= target + 1e-12
        a = int(np.flatnonzero(allowed)[-1])
        k = at[sid][a]
        yield {
            "sid": sid,
            "scroll": obj,
            "share": float(GRID[a]),
            "marked": float(marked(population[sid])[k]),
            "fpr": float(curves[sid][0][k]),
            "recall": float(curves[sid][1][k]),
            "own_label_recall": float(curves[sid][1][cutoff(curves[sid][0], target)]),
        }


def summary(rows, views, target, blanks):
    for r in rows:
        r["miss"] = miss(r["fpr"], target, blanks[r["sid"]])
    return {
        "typical": float(
            np.exp(by_scroll({r["sid"]: np.log(r["miss"]) for r in rows}, views))
        ),
        "worst": max(r["miss"] for r in rows),
        "recall": float(by_scroll({r["sid"]: r["recall"] for r in rows}, views)),
        "views": rows,
    }


def main():
    plan = json.loads(PROTOCOL.read_text())
    specs = [c for c, _ in cases()]
    views = {c["sid"]: c["scroll"] for c in specs}
    report, passes = {}, {}
    for arm, data in arms(specs).items():
        curves = {s: curve(h) for s, (h, _) in data.items()}
        population = {s: p for s, (_, p) in data.items()}
        blanks = {s: int(h[0].sum()) for s, (h, _) in data.items()}
        report[arm] = {}
        for target in plan["targets"]:
            fixed = [
                {
                    "sid": r["sid"],
                    "scroll": r["scroll"],
                    "fpr": float(r["transfer_fpr"]),
                    "recall": float(r["transfer_recall"]),
                }
                for r in transfer(curves, views, target)
            ]
            ranked = list(shares(curves, population, views, target))
            row = {
                "share": summary(ranked, views, target, blanks),
                "threshold": summary(fixed, views, target, blanks),
            }
            report[arm][str(target)] = row
            print(
                arm,
                f"{target:.0%}",
                *(
                    f"{k} typical {v['typical']:.2f}x worst {v['worst']:.2f}x"
                    for k, v in row.items()
                ),
            )
        primary = report[arm]["0.04"]["share"]
        passes[arm] = primary["typical"] <= 2 and primary["worst"] <= 3
    report["passes"] = passes
    report["recommend"] = all(passes.values())
    (RESULTS / "share.json").write_text(json.dumps(report, indent=1) + "\n")
    print(passes)


if __name__ == "__main__":
    main()
