"""Does a label-free placement estimate improve agreement with reference masks?"""

import csv
import json
from pathlib import Path

import numpy as np

from bench import ROOT, metrics, summarize
from bench_precision import verify
from field import RESULTS, cases, reference

PROTOCOL = Path(__file__).with_name("align_protocol.json")
BLOCK = 384


def moved(image, points, step):
    """Scores for corrected[y, x] = image[y + dy, x + dx]; 0 where the source is absent."""
    y, x = (p + d for p, d in zip(points, step, strict=True))
    inside = (y >= 0) & (x >= 0) & (y < image.shape[0]) & (x < image.shape[1])
    out = np.zeros(len(y), image.dtype)
    out[inside] = image[y[inside], x[inside]]
    return out


def hist(ink, scores, group=None, n=1):
    group = 0 if group is None else group
    key = (group * 2 + ink) * 65536 + scores.astype("i8")
    return np.bincount(key, minlength=n * 131072).reshape(n, 2, 65536)


def interval(blocks, draws, rng):
    """Paired AP difference, second arm minus first, resampling blocks of one view."""
    n = len(blocks[0])
    out = np.empty(draws)
    for i in range(draws):
        w = np.bincount(rng.integers(n, size=n), minlength=n)
        a, b = (metrics(np.tensordot(w, h, 1))["ap"] for h in blocks)
        out[i] = b - a
    return out


def coarse(h):
    """256 equal score bins keep the bootstrap small; point estimates use all 65,536."""
    return h.reshape(*h.shape[:-1], 256, 256).sum(-1)


def local_moves():
    """Whole-pixel move per view from its own label-free rotation tiles."""
    with (RESULTS / "placement.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    return {
        sid: tuple(
            int(
                np.rint(
                    np.median(
                        [float(r[f"reader_v3_{a}"]) for r in rows if r["sid"] == sid]
                    )
                )
            )
            for a in ("dy", "dx")
        )
        for sid in {r["sid"] for r in rows}
    }


def main():
    plan = json.loads(PROTOCOL.read_text())
    arms = {k: tuple(v) for k, v in plan["arms"].items()}
    own = local_moves()
    views, rows, spread = {}, [], {}
    rng = np.random.default_rng(221226)
    report = {"dropped": {}, "own_moves": own, "grid": {}}
    for c, _ in cases():
        sid = c["sid"]
        views[sid] = c["scroll"]
        path = ROOT / "stock" / f"{sid}.npy"
        verify(path, c["stock_sha256"])
        image, label = np.load(path), reference(c)
        points = np.nonzero(label)
        scores = {k: moved(image, points, s) for k, s in arms.items()}
        keep = np.logical_and.reduce([v > 0 for v in scores.values()])
        report["dropped"][sid] = int((~keep).sum())
        ink = (label[points] == 2)[keep].astype("i8")
        block = points[0][keep] // BLOCK * (label.shape[1] // BLOCK + 1)
        ids, block = np.unique(block + points[1][keep] // BLOCK, return_inverse=True)
        for arm, v in scores.items():
            rows.append(
                {"sid": sid, "scroll": views[sid], "model": arm}
                | {k: float(m[0]) for k, m in metrics(hist(ink, v[keep])).items()}
            )
        pair = [
            coarse(hist(ink, scores[k][keep], block, len(ids)))
            for k in ("stock", "corrected")
        ]
        spread[sid] = interval(pair, 2000, rng)
        if sid in own:
            v = moved(image, points, own[sid])[keep]
            rows.append(
                {"sid": sid, "scroll": views[sid], "model": "own_view"}
                | {
                    k: float(m[0])
                    for k, m in metrics(hist(ink, np.maximum(v, 1))).items()
                }
            )
        print(
            sid,
            {r["model"]: round(r["ap"], 5) for r in rows if r["sid"] == sid},
            flush=True,
        )
    fixed = [r for r in rows if r["model"] in arms]
    report |= summarize(fixed, views, list(arms))
    objects = list(dict.fromkeys(views.values()))
    draws = np.mean(
        [
            np.mean([spread[s] for s, o in views.items() if o == obj], 0)
            for obj in objects
        ],
        0,
    )
    ap = {(r["sid"], r["model"]): r["ap"] for r in fixed}
    mean, per = report["equal_object"], report["per_object"]
    report["ap_gain"] = mean["corrected"]["ap"] - mean["stock"]["ap"]
    report["ap_gain_95"] = np.percentile(draws, [2.5, 97.5]).tolist()
    report["view_gain_95"] = {
        s: np.percentile(d, [2.5, 97.5]).tolist() for s, d in spread.items()
    }
    report["scrolls_improved"] = [
        o for o in objects if per[o]["corrected"]["ap"] > per[o]["stock"]["ap"]
    ]
    report["views_first"] = [
        s for s in views if max(arms, key=lambda a: ap[s, a]) == "corrected"
    ]
    report["confirmed"] = bool(
        report["ap_gain_95"][0] > 0
        and len(report["scrolls_improved"]) >= 3
        and len(report["views_first"]) >= 6
        and mean["corrected"]["fpr"] <= mean["stock"]["fpr"]
    )
    with (RESULTS / "align.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (RESULTS / "align.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    keys = (
        "ap_gain",
        "ap_gain_95",
        "scrolls_improved",
        "views_first",
        "confirmed",
        "dropped",
    )
    print(json.dumps({k: report[k] for k in keys}, indent=1))
    print(json.dumps({"mean": mean, "per_scroll": per}, indent=1))


if __name__ == "__main__":
    main()
