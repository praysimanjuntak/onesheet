"""Evaluate the fixed decoder difference on separate objects, retaining the original controls."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from bench import summarize
from rescue_context import HOME, PLAN, RUN
from rescue_v3_score import MODELS, SCORES, collect, paired
from sources import digest
from v3_score import OUT

DELTA = json.loads(Path(__file__).with_name("rescue_delta_protocol.json").read_text())
ALL = [*MODELS, "delta"]
FRESH = Path("data/consensus/fresh")


def matched_changes(truth, scores):
    """Secondary diagnostic: no more blank calls marked ink than stock at 80% recall."""
    positive = scores[0, truth]
    k = len(positive) - int(np.ceil(0.8 * len(positive)))
    base = scores[0] >= np.partition(positive, k)[k]
    budget = int((base & ~truth).sum())
    result = {}
    for name, s in zip(ALL[1:], scores[1:], strict=True):
        # Do not split score ties to meet the budget.
        above = np.bincount(s[~truth], minlength=65536)[::-1].cumsum()
        threshold = len(above) - int(above.searchsorted(budget, side="right"))
        called = s >= threshold
        fp = int((called & ~truth).sum())
        if fp > budget:
            raise ValueError("blank budget exceeded")
        gained = int((truth & ~base & called).sum())
        lost = int((truth & base & ~called).sum())
        result[name] = {"fp": fp, "rescued": gained, "lost": lost, "net": gained - lost}
    return {"stock_fp": budget, "stock_tp": int((base & truth).sum()), "models": result}


def evaluate(rows):
    results = {}
    for key, plan in [("separate", DELTA), ("discovery", PLAN)]:
        selected = [r for r in rows if r["sid"] in plan["views"]]
        results[key] = summarize(selected, plan["views"], ALL)
    failures = []
    for obj, per in results["separate"]["per_object"].items():
        if per["delta"]["ap"] <= per["base"]["ap"]:
            failures.append(obj + ": AP did not exceed stock")
        if per["delta"]["fpr"] > per["base"]["fpr"] + 0.005:
            failures.append(obj + ": FPR increased by >0.5 pp")
    return {**results, "passes": not failures, "failures": failures}


def inputs(sid, case, root, original, rect, rebuild):
    run = RUN / "delta"
    label_path = root / (sid + "-labels.npy")
    prior = sid in PLAN["views"]
    spec = PLAN if prior else DELTA
    if (
        case["scroll"] != spec["views"][sid]
        or digest(label_path) != spec["label_sha256"][sid]
    ):
        raise ValueError("wrong test reference: " + sid)
    label = np.load(label_path, mmap_mode="r")
    path = run / "scores" / (sid + ".npz")
    models = ["delta"] if prior else ALL
    if rebuild:
        if prior:
            for arm, expected in original["sources"][sid]["map_sha256"].items():
                key = arm if arm == "base" else f"{arm}-{PLAN['seeds'][0]}"
                if digest(run / "maps" / f"{sid}-{key}.npy") != expected:
                    raise ValueError("the unchanged control did not replay: " + key)
        collect(sid, label, rect, path, models, run)
    with np.load(path) as z:
        if z["models"].tolist() != models:
            raise ValueError("incorrect score order")
        pred, crops = z["predictions"], z["crops"]
        hashes = dict(zip(models, z["hashes"].tolist(), strict=True))
    if prior:
        old = SCORES / (sid + ".npz")
        if digest(old) != original["sources"][sid]["scores_sha256"]:
            raise ValueError("changed original scores")
        with np.load(old) as z:
            pred = np.concatenate((z["predictions"], pred))
            hashes = {**original["sources"][sid]["map_sha256"], **hashes}
    return label, pred, crops, {"scores_sha256": digest(path), "map_sha256": hashes}


def main(rebuild):
    original = json.loads((OUT / "rescue-v3.json").read_text())
    fixed = {
        r["segment"].split()[-1]: (r["row"], r["col"])
        for r in json.loads((OUT / "rescue-transfer.json").read_text())
    }
    page = Image.new("RGB", (1510, 700), "#10191e")
    text = ImageDraw.Draw(page)
    text.text(
        (15, 10),
        "OneSheet Rescue  /  Fixed decoder difference on two separate scrolls",
        font_size=26,
        fill="white",
    )
    text.text(
        (15, 51),
        "Stock plus the difference of the two updates. Same CT, crop and display scale. Public reference regions, not optical ground truth.",
        font_size=17,
        fill="#bed1dc",
    )
    for i, name in enumerate(
        [
            "Reference",
            "Stock Reader V3",
            "Uncertainty control",
            "Fine opposition",
            "Stock + difference",
        ]
    ):
        text.text((15 + 298 * i, 89), name, font_size=19, fill="#84d6c4")
    rows, views = [], {}
    rng = np.random.default_rng(DELTA["bootstrap_seed"])
    for root, plan in [(FRESH, DELTA), (HOME / "test", PLAN)]:
        cases = {c["sid"]: c for c in json.loads((root / "cases.json").read_text())}
        for j, (sid, obj) in enumerate(plan["views"].items()):
            c = cases[sid]
            y, x = fixed[sid]
            rect = np.s_[y : y + 256, x : x + 512]
            label, pred, crops, source = inputs(sid, c, root, original, rect, rebuild)
            rates, stats = paired(label, c["origin"], pred, rng, ALL)
            point = matched_changes(label[label > 0] == 2, pred)
            views[sid] = {**source, **stats, "fixed_fp_diagnostic": point}
            for i, name in enumerate(ALL):
                rows.append(
                    {
                        "scroll": obj,
                        "sid": sid,
                        "model": name,
                        "support": c["n"],
                        "ink": c["ink"],
                        **{k: float(v[i]) for k, v in rates.items()},
                    }
                )
            print(sid, rates["ap"], rates["fpr"], flush=True)
            if sid in DELTA["views"]:
                ref = label[rect]
                top = 130 + 190 * j
                text.text(
                    (15, top),
                    f"PHerc{obj} / {sid}     full-view AP: "
                    + "   /   ".join(f"{v:.5f}" for v in rates["ap"]),
                    font_size=16,
                    fill="white",
                )
                lo, hi = np.percentile(crops[0][ref > 0], [50, 99.5])
                truth = np.array([[15, 43, 61], [10, 12, 13], [248, 246, 229]], "u1")[
                    ref
                ]
                images = [
                    Image.fromarray(truth),
                    *[
                        Image.fromarray(
                            np.clip(
                                (m.astype("f4") - lo) * 255 / (hi - lo), 0, 255
                            ).astype("u1")
                        )
                        for m in crops
                    ],
                ]
                for i, im in enumerate(images):
                    page.paste(im.resize((290, 145)), (15 + i * 298, top + 26))
    result = evaluate(rows)
    with (OUT / "rescue-delta.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "rescue-delta.json").write_text(
        json.dumps({**result, "views": views}, indent=2, allow_nan=False) + "\n"
    )
    page.save(OUT / "rescue-delta.png")
    print(result["separate"], result["failures"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--collect", action="store_true")
    main(cli.parse_args().collect)
