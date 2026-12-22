"""Score the predeclared comparison. No threshold fitted on transfer data."""

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

DATA = Path("data")
RUN = DATA / "experiment"
OUT = Path("results")
PROTOCOL = json.loads(Path(__file__).with_name("protocol.json").read_text())
ARMS = PROTOCOL["arms"]
SEEDS = PROTOCOL["seeds"]


def binary(labels, scores):
    """Exact AP and ROC-AUC, grouping all ties, independent of input order."""
    levels, idx = np.unique(scores, return_inverse=True)
    if not np.all(np.isfinite(levels)):
        raise ValueError("nonfinite scores")
    n = np.bincount(idx)[::-1]
    p = np.bincount(idx, weights=labels)[::-1]
    tp, fp = np.cumsum(p), np.cumsum(n - p)
    if tp[-1] == 0 or fp[-1] == 0:
        raise ValueError("both classes required")
    losses = np.sum((fp - (n - p) / 2) * p)
    return {
        "n": len(labels),
        "ink": int(tp[-1]),
        "auc": float(1 - losses / (fp[-1] * tp[-1])),
        "ap": float(np.sum(p * tp / (tp + fp)) / tp[-1]),
    }


def decision(duo):
    # Each row contains the positive and then the negative member of a pair.
    pos, neg = duo.T
    k = len(pos) - int(np.ceil(PROTOCOL["primary_recall"] * len(pos)))
    threshold = np.partition(pos, k)[k]
    return {
        "pairs": len(pos),
        "threshold": float(threshold),
        "recall": float((pos >= threshold).mean()),
        "fpr": float((neg >= threshold).mean()),
        "false": int((neg >= threshold).sum()),
        "ordering": float(((pos > neg).sum() + 0.5 * (pos == neg).sum()) / len(pos)),
    }


def pair_rows(site):
    with np.load(DATA / "points" / (site["site"] + ".npz")) as f:
        y, ij, xyz = f["y"], f["pairs"], f["xyz"]
    discordant = ij[y[ij].sum(1) == 1]
    ordered = discordant[
        np.arange(len(discordant))[:, None],
        np.argsort(-y[discordant].astype(int), axis=1),
    ]
    narrow = np.linalg.norm(xyz[ordered[:, 0]] - xyz[ordered[:, 1]], axis=1) <= 22
    return y, ordered, narrow, ij[y[ij].sum(1) == 2]


def evaluate_sites():
    sites = [
        s
        for s in json.loads((DATA / "points/sites.json").read_text())
        if s["split"] == "test"
    ]
    lookup = {r["site"]: pair_rows(r) for r in sites}
    test = {}
    for arm in ARMS:
        for seed in SEEDS:
            with np.load(RUN / f"{arm}-{seed}" / "heldout.npz") as f:
                test[f"{arm}-{seed}"] = dict(f)
        test[arm] = {
            k: np.mean([test[f"{arm}-{s}"][k] for s in SEEDS], axis=0) for k in lookup
        }
    summary, predictions = [], {}
    for key, scores in test.items():
        for obj in ["all", *sorted({s["scroll"] for s in sites})]:
            keys = [s["site"] for s in sites if obj in ("all", s["scroll"])]
            anchor = binary(
                np.concatenate([lookup[k][0] for k in keys]),
                np.concatenate([scores[k] for k in keys]),
            )
            both = np.concatenate([scores[k][lookup[k][3]] for k in keys])
            for subset in ("all", "close"):
                blocks = {}
                for k in keys:
                    _, idx, near, _ = lookup[k]
                    pred = scores[k][idx if subset == "all" else idx[near]]
                    if len(pred):
                        blocks[k] = pred
                if not blocks:
                    continue
                if obj == "all":
                    predictions[key, subset] = blocks
                perf = decision(np.concatenate(list(blocks.values())))
                summary.append(
                    dict(
                        model=key,
                        scroll=obj,
                        stratum=subset,
                        sites=len(blocks),
                        **anchor,
                        **perf,
                        both_n=len(both),
                        both_retained=int((both >= perf["threshold"]).all(1).sum()),
                    )
                )
    write_csv("heldout.csv", summary)
    # Draw whole sites within each source; repeated pixels on a site are not
    # independent. Re-estimate each arm's recall cutoff inside each replicate.
    intervals = {}
    for subset in ("all", "close"):
        base, changed = (predictions[a, subset] for a in ("band", "paired"))

        def delta(keys, versions=(base, changed)):
            a, b = [
                decision(np.concatenate([vs[k] for k in keys]))["fpr"]
                for vs in versions
            ]
            return b - a

        rng = np.random.default_rng(9873)
        groups = [
            [k for k in base if k.startswith(obj + "_")]
            for obj in sorted({s["scroll"] for s in sites})
        ]
        draws = [
            delta([k for g in groups for k in rng.choice(g, len(g))])
            for _ in range(2000)
        ]
        intervals[subset] = {
            "estimate": delta(list(base)),
            "p025_p975": np.quantile(draws, [0.025, 0.975]).tolist(),
            "blocks": len(base),
        }
    (OUT / "bootstrap.json").write_text(json.dumps(intervals, indent=2) + "\n")
    for r in summary:
        if r["scroll"] == "all" and r["stratum"] == "all":
            print(
                r["model"],
                r["pairs"],
                "FPR {:.4f} ordering {:.4f} AP {:.4f} AUC {:.4f}".format(
                    r["fpr"], r["ordering"], r["ap"], r["auc"]
                ),
            )
    print(intervals)


def write_csv(name, rows):
    with (OUT / name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def draw(case, data, maps):
    h, w = data["shape"]
    page = Image.new("RGB", (2 * w + 12, 2 * h + 64), "#171a1d")
    pen = ImageDraw.Draw(page)
    y = data["label"]
    for n, (title, pixels) in enumerate(maps.items()):
        array = np.zeros((h * w, 3), dtype="u1")
        array[:] = (13, 33, 51)
        usable = y >= 0 if n == 0 else np.ones(len(y), bool)
        value = y.astype("f4") if n == 0 else 1 / (1 + np.exp(-pixels))
        array[data["pixel"][usable]] = np.round(value[usable, None] * 255).astype("u1")
        x0, y0 = n % 2 * (w + 12), n // 2 * (h + 32)
        pen.text(
            (x0 + 4, y0 + 6),
            case["scroll"] + " " + case["segment"][:14] + " / " + title,
            fill="white",
        )
        page.paste(Image.fromarray(array.reshape(h, w, 3)), (x0, y0 + 26))
    page.save(OUT / (case["segment"][:14] + ".png"))


def transfer():
    rows = []
    for case in json.loads((DATA / "controls/index.json").read_text()):
        key = case["segment"]
        with np.load(DATA / "controls" / (key + ".npz")) as f:
            data = dict(f)
        label = data["label"]
        valid = label >= 0
        images = {"reference (blue = unlabelled)": None}
        for arm in ARMS:
            preds = {
                f"{arm}-{s}": np.load(RUN / f"{arm}-{s}" / (key + ".npy"))
                for s in SEEDS
            }
            preds[arm] = np.mean(list(preds.values()), axis=0)
            for name, p in preds.items():
                for position, score in [("point", p[:, 2]), ("band2", p.max(1))]:
                    rows.append(
                        dict(
                            scroll=case["scroll"],
                            segment=key,
                            model=name,
                            position=position,
                            **binary(label[valid], score[valid]),
                        )
                    )
            images[arm + " / point probability"] = preds[arm][:, 2]
        draw(case, data, images)
    write_csv("transfer.csv", rows)
    for obj in sorted({r["scroll"] for r in rows}):
        for arm in ARMS:
            sub = [
                r
                for r in rows
                if r["scroll"] == obj and r["model"] == arm and r["position"] == "point"
            ]
            print(
                obj,
                arm,
                "AP {:.4f} AUC {:.4f}".format(
                    *tuple(np.mean([r[k] for r in sub]) for k in ("ap", "auc"))
                ),
            )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    evaluate_sites()
    transfer()
