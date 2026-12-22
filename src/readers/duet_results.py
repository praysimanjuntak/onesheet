"""Make the compact per-pair reader replay and the full reference tables."""

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.ndimage import gaussian_filter, gaussian_filter1d

from bench import metrics
from duet import HOME, PACK, PLAN, SCROLLS, TEST
from duet_score import bootstrap, columns, evaluate
from pack import write_json
from score import write_csv
from sources import ROOT, digest


def competing_peaks(ray):
    """Two CT peaks inside +/-7 with substantial intervening contrast. Not two ink peaks."""
    ct = gaussian_filter1d(ray.astype("f4"), 1, axis=1)
    mid = ct[:, 1:-1]
    peak = np.where((mid >= 85) & (mid > ct[:, :-2]) & (mid >= ct[:, 2:]), mid, 0)
    left = np.maximum.accumulate(peak, axis=1)
    right = np.maximum.accumulate(peak[:, ::-1], axis=1)[:, ::-1]
    return (np.minimum(left[:, :-4], right[:, 4:]) - mid[:, 2:-2] >= 35).any(1)


def plane_smooth(image, support, spacing):
    """Do not allow zero-padded tiles to darken the result. Use no ink masks."""
    sigma = 100 / spacing
    weight = gaussian_filter(support.astype("f4"), sigma, mode="constant")
    avg = gaussian_filter(image * support, sigma, mode="constant")
    np.divide(avg, weight, out=avg, where=weight > 0)
    return (image + avg) / 2


def readers():
    yield "reader", HOME / "maps", "base"
    yield "argus", HOME / "argus/maps", "base"
    for arm in PLAN["arms"]:
        for seed in PLAN["seeds"]:
            key = f"{arm}-{seed}"
            yield key, HOME / "maps", key


def inference_support(case, ct):
    support = np.zeros(case["shape"], bool)
    for y, x in case["tiles"]:
        if ct[:, y : y + 384, x : x + 384].any():
            support[y : y + 384, x : x + 384] = True
    return support


def gather(table, cases, obj):
    scores = {name: np.empty((len(table), 2), "f4") for name, _, _ in readers()}
    for key in ("reader-plane", "argus-plane"):
        scores[key] = np.empty((len(table), 2), "f4")
    flagged = np.zeros((len(table), 2), bool)
    sides = columns(table, "segment")
    if set(sides.ravel()) != {c["sid"] for c in cases}:
        raise ValueError("missing paired reference")
    for c in cases:
        sid = c["sid"]
        which = np.nonzero(sides == sid)
        pos = tuple(
            columns(table, d)[which] - o
            for d, o in zip(("row", "col"), c["origin"], strict=True)
        )
        ct = np.load(TEST / f"{sid}.npy", mmap_mode="r")
        flagged[which] = competing_peaks(ct[:, pos[0], pos[1]].T)
        support = inference_support(c, ct)
        if not support[pos].all():
            raise ValueError(f"partial inference: {sid}")
        for key, folder, suffix in readers():
            data = np.load(folder / f"{sid}-{suffix}.npy", mmap_mode="r")
            scores[key][which] = data[pos].astype("f4") / 65535
            if key in ("reader", "argus"):
                filtered = plane_smooth(
                    data.astype("f4") / 65535, support, SCROLLS[obj]
                )
                scores[key + "-plane"][which] = filtered[pos]
    for key in ("reader", "argus"):
        scores[key + "-half"] = np.where(flagged, scores[key] / 2, scores[key])
    with np.load(HOME / f"{obj}-volume.npz") as volume:
        for key in ("stos", "lift9"):
            rays = volume[key]
            scores[key] = rays[:, :, 4]
            scores[key + "-max4"] = rays.max(2)
    np.savez_compressed(PACK / f"{obj}-scores.npz", **scores, competing=flagged)
    return scores, flagged


def replay(obj, table, scores, flagged):
    intervals, rows = {}, []
    for name, p in scores.items():
        methods = [(name, None)]
        if name in ("reader", "argus"):
            methods.append((name + "-reject", ~flagged))
        for label, use in methods:
            for row in evaluate(table, p, use):
                rows.append(dict(scroll=obj, model=label, **row))
                if row["stratum"] == "all" and row["target"] == 0.8:
                    print(
                        obj,
                        label,
                        *(
                            row[k]
                            for k in (
                                "neighbor_error",
                                "both_recovered",
                                "narrow_recall",
                                "ap",
                            )
                        ),
                        flush=True,
                    )
    for name in ("reader", "argus"):
        a, b = [
            bootstrap(table, scores[k], PLAN["bootstrap_seed"])
            for k in (name, name + "-plane")
        ]
        intervals[name] = {}
        for k in a:
            diff = b[k] - a[k]
            finite = diff[np.isfinite(diff)]
            intervals[name][k] = {
                "valid": len(finite),
                "interval": np.quantile(finite, [0.025, 0.975]).tolist()
                if len(finite)
                else None,
            }
    return rows, intervals


def transfer():
    out = []
    for root in (ROOT / "consensus/fresh", TEST):
        for c in json.loads((root / "cases.json").read_text()):
            if c["scroll"] == "0343P":
                continue
            sid = c["sid"]
            y = np.load(root / f"{sid}-labels.npy")
            valid = y != 0
            offsets = (y[valid].astype("i4") - 1) * 65536
            for name, folder, suffix in readers():
                path = folder / f"{sid}-{suffix}.npy"
                score = np.load(path, mmap_mode="r")[valid]
                hist = np.bincount(offsets + score, minlength=131072).reshape(2, 65536)
                out.append(
                    dict(
                        scroll=c["scroll"],
                        sid=sid,
                        model=name,
                        sha256=digest(path),
                        **metrics(hist),
                    )
                )
    write_csv("duet-transfer.csv", out)


def main():
    review = json.loads(Path(__file__).with_name("duet_review.json").read_text())
    key = json.loads((PACK / "review-key.json").read_text())
    if len(key) != review["reviewed"]:
        raise ValueError("review key mismatch")
    judgments, results, uncertainty = [], [], {}
    cases = json.loads((TEST / "cases.json").read_text())
    for obj in SCROLLS:
        table = pq.read_table(PACK / f"{obj}.parquet")
        for num, (scroll, i) in enumerate(key, 1):
            if obj == scroll:
                judgments.append(
                    {
                        "number": num,
                        "scroll": scroll,
                        "row": i,
                        "votes": table["gap_votes"][i].as_py(),
                        "clear": int(num in review["clear"]),
                    }
                )
        scores, flagged = gather(table, [c for c in cases if c["scroll"] == obj], obj)
        rows, uncertainty[obj] = replay(obj, table, scores, flagged)
        results.extend(rows)
    write_csv("duet-review.csv", sorted(judgments, key=lambda r: r["number"]))
    write_csv("duet.csv", results)
    write_json(Path("results/duet-bootstrap.json"), uncertainty)
    transfer()


if __name__ == "__main__":
    main()
