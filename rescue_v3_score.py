"""Offline scores for the fixed paired V3 run, with no Villa or GPU dependency."""

import argparse
import csv
import json

import numpy as np
from PIL import Image, ImageDraw

from rescue_context import HOME, PLAN, RUN
from sources import digest
from v3_score import OUT, metrics

MODELS = ["base", *PLAN["arms"]]
SCORES = RUN / "scores"


def collect(sid, label, rect, path, models=MODELS, run=RUN):
    predictions = []
    crops = []
    hashes = {}
    for model in models:
        key = model if model == "base" else f"{model}-{PLAN['seeds'][0]}"
        p = run / "maps" / f"{sid}-{key}.npy"
        m = np.load(p, mmap_mode="r")
        if m.shape != label.shape or m.dtype != np.uint16:
            raise ValueError("wrong V3 output grid")
        predictions.append(m[label != 0])
        crops.append(m[rect])
        hashes[model] = digest(p)
    path.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        path,
        models=models,
        predictions=np.stack(predictions),
        crops=np.stack(crops),
        hashes=list(hashes.values()),
    )


def paired(label, origin, pred, rng, models=MODELS):
    """Compare the last model to every preceding arm on the same sampled blocks."""
    y, x = np.nonzero(label)
    if pred.shape != (len(models), len(y)) or pred.dtype != np.uint16:
        raise ValueError("expected a uint16 score per model and supervised pixel")
    width = (origin[1] + label.shape[1] + 511) // 512
    address = ((y + origin[0]) // 512) * width + (x + origin[1]) // 512
    blocks, index = np.unique(address, return_inverse=True)
    k = len(blocks)
    cls = (label[y, x].astype("i4") - 1) * 65536
    hist = np.empty((k, len(models), 2, 2048), "i8")
    exact = []
    for i, scores in enumerate(pred):
        joint = cls + scores
        exact.append(np.bincount(joint, minlength=131072).reshape(2, 65536))
        hist[:, i] = np.bincount(
            index * 4096 + (joint >> 5), minlength=k * 4096
        ).reshape(k, 2, 2048)
    if k == 1:
        return metrics(np.stack(exact)), {"blocks": 1, "draws": 0, "ap_delta_95": None}
    differences = []
    for _ in range(25):
        weights = rng.multinomial(k, np.full(k, 1 / k), size=40)
        draw = (weights.astype("f8") @ hist.reshape(k, -1)).reshape(
            len(weights), len(models), 2, 2048
        )
        valid = (draw[:, 0].sum(-1) > 0).all(1)
        if valid.any():
            ap = metrics(draw[valid])["ap"]
            differences.append(ap[:, -1:] - ap[:, :-1])
    delta = np.concatenate(differences)
    return metrics(np.stack(exact)), {
        "blocks": k,
        "draws": len(delta),
        "ap_delta_95": {
            name: np.quantile(delta[:, i], [0.025, 0.975]).tolist()
            for i, name in enumerate(models[:-1])
        },
    }


def summarize(rows, views, models):
    seen = {(r["sid"], r["model"]) for r in rows}
    if len(seen) != len(rows) or seen != {(sid, m) for sid in views for m in models}:
        raise ValueError("incomplete or repeated view")
    measures = {}
    for obj in dict.fromkeys(views.values()):
        per = {}
        for model in models:
            group = [r for r in rows if views[r["sid"]] == obj and r["model"] == model]
            per[model] = {
                k: float(np.mean([r[k] for r in group])) for k in ("ap", "auc", "fpr")
            }
        measures[obj] = per
    overall = {
        m: {
            k: float(np.mean([v[m][k] for v in measures.values()]))
            for k in ("ap", "auc", "fpr")
        }
        for m in models
    }
    return {"per_object": measures, "equal_object": overall}


def decision(rows):
    summary = summarize(rows, PLAN["views"], MODELS)
    failures = []
    for obj, per in summary["per_object"].items():
        for model in ("base", "uncertain"):
            if per["opposing_fine"]["ap"] <= per[model]["ap"]:
                failures.append(f"{obj}: AP did not exceed {model}")
            if per["opposing_fine"]["fpr"] > per[model]["fpr"] + 0.01:
                failures.append(f"{obj}: false positives up >1 pp vs {model}")
    return {**summary, "recommend": not failures, "failures": failures}


def main(rebuild):
    refs = HOME / "test"
    cases = {s["sid"]: s for s in json.loads((refs / "cases.json").read_text())}
    controls = {
        s["segment"]: s["origin"]
        for s in json.loads((OUT / "controls.json").read_text())
    }
    page = Image.new("RGB", (1460, 1370), "#10191e")
    pen = ImageDraw.Draw(page)
    pen.text(
        (16, 10),
        "OneSheet Rescue  /  Does training on filtered V4 labels improve Reader V3?",
        font_size=28,
        fill="white",
    )
    pen.text(
        (16, 54),
        "Identical native CT, frozen encoder, crop order and class budgets. Same V3 display range across each row. Navy: ignored.",
        font_size=17,
        fill="#bed1dc",
    )
    for j, h in enumerate(
        ["Reference", "Stock Reader V3", "Drop uncertain V4", "Drop opposed V4"]
    ):
        pen.text((16 + 360 * j, 92), h, font_size=21, fill="#84d6c4")
    rng = np.random.default_rng(PLAN["bootstrap_seed"])
    rows, intervals, pins = [], {}, {}
    for k, (sid, obj) in enumerate(PLAN["views"].items()):
        c = cases[sid]
        source = refs / f"{sid}-labels.npy"
        if digest(source) != PLAN["label_sha256"][sid] or c["scroll"] != obj:
            raise ValueError("evaluation reference changed")
        label = np.load(source, mmap_mode="r")
        if np.count_nonzero(label) != c["n"] or (label == 2).sum() != c["ink"]:
            raise ValueError("reference class mismatch")
        y, x = controls[c["segment"]]
        r, t = np.subtract((y, x), c["origin"])
        rect = np.s_[r : r + 384, t : t + 640]
        path = SCORES / (sid + ".npz")
        if rebuild:
            collect(sid, label, rect, path)
        with np.load(path) as z:
            if z["models"].tolist() != MODELS:
                raise ValueError("model order changed")
            pred, crops = z["predictions"], z["crops"]
            pins[sid] = {
                "map_sha256": dict(zip(MODELS, z["hashes"].tolist(), strict=True)),
                "scores_sha256": digest(path),
                "origin_yx": [y, x],
            }
        rates, intervals[sid] = paired(label, c["origin"], pred, rng)
        for i, name in enumerate(MODELS):
            rows.append(
                {
                    "scroll": obj,
                    "sid": sid,
                    "model": name,
                    "support": c["n"],
                    "ink": c["ink"],
                    **{key: float(v[i]) for key, v in rates.items()},
                }
            )
        top = 135 + k * 246
        pen.text(
            (16, top),
            f"PHerc{obj} / {sid}     row {y}, col {x}     full-view AP: "
            + "   /   ".join(f"{v:.5f}" for v in rates["ap"]),
            font_size=17,
            fill="white",
        )
        ref = label[rect]
        lo, hi = np.percentile(crops[0][ref > 0], [50, 99.5])
        truth = np.array([[15, 43, 61], [10, 12, 13], [248, 246, 229]], "u1")[ref]
        images = [
            Image.fromarray(truth),
            *[
                Image.fromarray(
                    np.clip((m.astype("f4") - lo) * 255 / (hi - lo), 0, 255).astype(
                        "u1"
                    )
                )
                for m in crops
            ],
        ]
        for j, img in enumerate(images):
            page.paste(img.resize((350, 210)), (16 + j * 360, top + 26))
        print(sid, rates["ap"], flush=True)
    result = decision(rows)
    print(result)
    with (OUT / "rescue-v3.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "rescue-v3.json").write_text(
        json.dumps(
            {**result, "views": intervals, "sources": pins}, indent=2, allow_nan=False
        )
        + "\n"
    )
    page.save(OUT / "rescue-v3.png")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--collect",
        action="store_true",
        help="collect final maps from a new fit before scoring",
    )
    main(cli.parse_args().collect)
