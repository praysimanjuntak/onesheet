"""Test fixed Rescue heads on all eight public BlankCheck views. No fitting here."""

import json

import numpy as np
from PIL import Image

from blank_score import inputs
from duet_panels import densest, sheet, target
from pack import write_json
from rescue_reader import MODEL, PLAN, load_weights, predict
from score import OUT, write_csv
from sources import digest
from v3_score import metrics

SCROLLS = ("0841", "1447", "0306B", "0846B")
BASELINES = ("reader", "argus", "mean", "fine")


def verdict(summary):
    avg = summary["equal_scroll"]
    failures = []
    for name in BASELINES:
        if avg["consensus"]["ap"] <= avg[name]["ap"]:
            failures.append(f"equal-scroll AP not above {name}")
    for obj in SCROLLS:
        per = summary[obj]
        if per["consensus"]["ap"] < per["argus"]["ap"] - 0.01:
            failures.append(f"{obj}: AP loss > 0.01 against Argus")
    if avg["consensus"]["fpr"] > avg["argus"]["fpr"]:
        failures.append("higher mean FPR than Argus")
    return {"recommend": not failures, "failures": failures}


def summarize(rows):
    def average(group):
        return {k: float(np.mean([r[k] for r in group])) for k in ("ap", "auc", "fpr")}

    keys = list(dict.fromkeys(r["model"] for r in rows))
    out = {}
    for obj in SCROLLS:
        out[obj] = {
            k: average([r for r in rows if r["scroll"] == obj and r["model"] == k])
            for k in keys
        }
    out["equal_scroll"] = {k: average([out[s][k] for s in SCROLLS]) for k in keys}
    return out


def main():
    weights = load_weights()
    rows, panels = [], []
    pins = json.loads((OUT / "blank.json").read_text())["source_sha256"]
    for obj, sid, files, ref, label in inputs():
        if (
            obj not in SCROLLS
            or obj == PLAN["object"]
            or {str(p): digest(p) for p in [*files, ref]} != pins.pop(sid)
        ):
            raise ValueError(f"wrong evaluation source: {sid}")
        reader, argus = (np.load(p, mmap_mode="r") for p in files)
        maps = predict(reader, argus, weights)
        valid = label > 0
        yy = label[valid].astype("i4") - 1
        offset = yy * 65536
        base = {
            "reader": reader,
            "argus": argus,
            "mean": np.rint((reader.astype("f4") + argus) * 0.5).astype("u2"),
        }
        for name, image in (base | maps).items():
            scores = image[valid]
            if not scores.all():
                raise ValueError(f"uncovered reference: {sid}")
            hist = np.bincount(offset + scores, minlength=131072).reshape(2, 65536)
            r = {k: float(v) for k, v in metrics(hist).items()}
            rows.append(
                {
                    "scroll": obj,
                    "sid": sid,
                    "model": name,
                    "support": len(yy),
                    "ink": int(yy.sum()),
                    **r,
                }
            )
        y, x = densest(label == 2)
        rect = np.s_[y : y + 256, x : x + 512]
        views = [target(label[rect])] + [
            Image.fromarray(np.rint(v[rect] / 257).astype("u1"))
            for v in (argus, maps["fine"], maps["consensus"])
        ]
        panels.append(({"segment": f"PHerc{obj}  /  {sid}", "row": y, "col": x}, views))
        print(
            obj,
            sid,
            {r["model"]: round(r["ap"], 5) for r in rows if r["sid"] == sid},
            flush=True,
        )
        del maps, base
    if pins or len(panels) != 8:
        raise ValueError("missing transfer views")
    summary = summarize(rows)
    result = {
        "weights_sha256": digest(MODEL),
        "rates": summary,
        "decision": verdict(summary),
    }
    write_csv("rescue-transfer.csv", rows)
    write_json(OUT / "rescue-summary.json", result)
    sheet(
        "rescue-transfer",
        "OneSheet Rescue  /  Held-out scrolls",
        "Native reference and unadjusted 0 to 1 scores. Same eight highest annotated ink mass crops as Duet. No gain-based selection.",
        ["Reference", "Argus V3", "Calibrated: fine only", "Calibrated: both scans"],
        panels,
    )
    print(summary["equal_scroll"], result["decision"])


if __name__ == "__main__":
    main()
