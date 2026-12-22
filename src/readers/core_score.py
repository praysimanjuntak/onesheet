"""Evaluate the Core trial without pooling old, new or known-exposed controls."""

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from core_data import HOME
from v3_data import HOME as PRIOR
from v3_score import compare

PLAN = json.loads(Path(__file__).with_name("core_protocol.json").read_text())
KEYS = ["base"] + [f"{arm}-{seed}" for arm in PLAN["arms"] for seed in PLAN["seeds"]]
FRESH = ("0306B", "0846B")
PRIOR_SCROLLS = ("0841", "1447")
OUT = Path("results")


def crop(labels):
    # Fixed 64px grid, selected solely by annotated ink count, not predictions.
    h, w = labels.shape
    ny, nx = h // 64, w // 64
    dh, dw = min(ny, 8), min(nx, 20)
    count = (labels[: ny * 64, : nx * 64] == 2).reshape(ny, 64, nx, 64).sum((1, 3))
    s = np.lib.stride_tricks.sliding_window_view(count, (dh, dw)).sum((-1, -2))
    r, c = np.unravel_index(np.argmax(s), s.shape)
    return tuple(int(v) * 64 for v in (r, c, dh, dw))


def draw(case, labels, maps):
    r, c, h, w = crop(labels)
    region = np.s_[r : r + h, c : c + w]
    ref = labels[region]
    img = Image.new("RGB", (2 * w + 14, 3 * (h + 35)), "#101417")
    pen = ImageDraw.Draw(img)
    cases = [
        ("Reference    /    navy = ignored", None),
        ("Registered full   1x", (1, 1)),
        ("Stock V3   1x", (1, 0)),
        ("Core   1x", (1, 3)),
        ("Stock V3   4x mirror", (4, 0)),
        ("Core   4x mirror", (4, 3)),
    ]
    lo, hi = np.percentile(maps[1][0][region][ref > 0], [25, 99.5])
    for i, (title, k) in enumerate(cases):
        if k is None:
            pixels = np.array([[16, 43, 62], [0, 0, 0], [255, 255, 255]], "u1")[ref]
        else:
            pixels = np.clip(
                (maps[k[0]][k[1]][region] - lo) * (255 / (hi - lo)), 0, 255
            ).astype("u1")
        x = (i % 2) * (w + 14)
        y = (i // 2) * (h + 35)
        pen.text(
            (x + 5, y + 7),
            f"PHerc{case['scroll']}    {title}",
            font_size=17,
            fill="white",
        )
        img.paste(Image.fromarray(pixels), (x, y + 32))
    img.save(OUT / f"core-{case['sid']}.png")
    return [r + case["origin"][0], c + case["origin"][1], h, w]


def summarize(rows, scrolls):
    summary = {}
    for method in ("base", *PLAN["arms"]):
        by_object = {}
        for obj in scrolls:
            selected = [
                r
                for r in rows
                if r["scroll"] == obj and r["model"].split("-")[0] == method
            ]
            by_object[obj] = {
                metric: float(np.mean([r[metric] for r in selected]))
                for metric in ("ap", "auc", "fpr")
            }
        by_object["macro"] = {
            k: float(np.mean([a[k] for a in by_object.values()]))
            for k in ("ap", "auc", "fpr")
        }
        summary[method] = by_object
    return summary


def evaluate(test):
    rows = []
    report = {}
    for case in json.loads((test / "cases.json").read_text()):
        sid = case["sid"]
        y = np.load(test / f"{sid}-labels.npy")
        if np.count_nonzero(y) != case["n"] or np.count_nonzero(y == 2) != case["ink"]:
            raise ValueError(sid)
        maps = {}
        diag = {}
        for cost, suffix in [(1, ""), (4, "-tta")]:
            maps[cost] = [
                np.load(HOME / "maps" / f"{sid}-{name}{suffix}.npy", mmap_mode="r")
                for name in KEYS
            ]
            if any(a.shape != y.shape or a.dtype != np.uint16 for a in maps[cost]):
                raise ValueError(f"incorrect map {sid}")
            measures, ci = compare(y, maps[cost], case["origin"])
            ci["vs_registered"] = ci.pop("vs_original")
            diag[f"{cost}x"] = ci
            for k, m in zip(KEYS, measures, strict=True):
                rows.append(
                    {
                        "scroll": case["scroll"],
                        "sid": sid,
                        "model": k,
                        "cost": cost,
                        "n": case["n"],
                        "ink": case["ink"],
                        **m,
                    }
                )
            print(sid, cost, [round(m["ap"], 5) for m in measures], flush=True)
        diag["strip_rc_hw"] = draw(case, y, maps)
        report[sid] = diag
    return rows, report


def main():
    rows, windows = evaluate(HOME / "fresh")
    prior, diagnostic = evaluate(PRIOR / "test")
    with (OUT / "core-reader.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows + prior)
    result = {"controls": windows | diagnostic}
    for cost in (1, 4):
        fresh = summarize([r for r in rows if r["cost"] == cost], FRESH)
        old = summarize([r for r in prior if r["cost"] == cost], PRIOR_SCROLLS)
        win = all(
            fresh["core"][obj]["ap"]
            > max(fresh[k][obj]["ap"] for k in ("base", "registered"))
            for obj in FRESH
        )
        result[f"{cost}x"] = {
            "fresh": fresh,
            "prior": old,
            "both_scrolls_improved": win,
        }
        print(cost, "fresh", fresh, "prior", old, "pass", win, flush=True)
    (OUT / "core-reader.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
