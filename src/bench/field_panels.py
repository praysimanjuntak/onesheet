"""Show observed CPU decisions and the same fixed regions for all full-window controls."""

import argparse
import csv
import json

import numpy as np
from PIL import Image, ImageDraw

from field import METHODS, RESULTS, cases, reference, regions, separate
from field_score import scores
from portable_score import ROOT

DARK = "#10191e"
LIGHT = "#f1ecdf"
MUTED = "#b9c8cb"
GREEN = "#8dd9d0"
PALETTE = np.array(
    [[15, 43, 61], [10, 12, 13], [248, 246, 229], [255, 152, 82], [187, 148, 249]], "u1"
)


def patch(image, mask):
    rgb = np.repeat(image[..., None], 3, axis=2)
    rgb[~mask] = PALETTE[0]
    return Image.fromarray(rgb)


def calls(labels, prob, threshold):
    hit = prob >= threshold
    fp = hit & (labels == 1)
    missed = ~hit & (labels == 2)
    view = labels.copy()
    view[fp] = 3
    view[missed] = 4
    return Image.fromarray(PALETTE[view]), int(fp.sum()), int(missed.sum())


def port():
    rows = json.loads((RESULTS / "portable.json").read_text())["stress_case"]
    sid = rows[0]["sid"]
    y = np.load(ROOT / (sid + ".npy"))
    page = Image.new("RGB", (1200, 803), DARK)
    pen = ImageDraw.Draw(page)
    pen.text(
        (19, 11),
        "OneSheet   /   Same input bytes, different CPU decisions",
        font_size=29,
        fill=LIGHT,
    )
    pen.text(
        (20, 54),
        "PHerc0841  /  20260220213127   /   ink_9um   /   25,556 true positives on each map. Counts are false-positive pixels.",
        font_size=18,
        fill=MUTED,
    )
    for i, name in enumerate(
        ["FP32", "Static INT8", "DynConv INT8", "Static, optimizer off"]
    ):
        pen.text((20 + 293 * i, 94), name, fill=GREEN, font_size=20)
    for i, (arch, host) in enumerate(
        [("x86_64", "Intel i7-14700"), ("arm64", "Apple M2")]
    ):
        with np.load(ROOT / (arch + ".npz")) as z:
            idx = z["ids"].tolist().index(sid)
            for j, arm in enumerate(["fp32", "static", "dynconv", "no_opt"]):
                row = next(r for r in rows if r["arch"] == arch and r["method"] == arm)
                p = z["ink_9um-" + arm][idx]
                img, fp, miss = calls(y, p, row["threshold"])
                if fp != row["fp"] or row["ink"] - miss != 25556:
                    raise ValueError("inconsistent chip annotations")
                x, top = 20 + 293 * j, 128 + 312 * i
                pen.text((x, top), f"{host}   {fp:,} FP", font_size=18, fill=LIGHT)
                page.paste(
                    img.resize((278, 278), Image.Resampling.NEAREST), (x, top + 25)
                )
    pen.text(
        (20, 758),
        "Cream = recovered ink. Orange = false ink. Violet = missed ink. Selected v0.9 stress chip, not a typical outcome.",
        font_size=18,
        fill=MUTED,
    )
    page.save(RESULTS / "portable.png")


def choose(sid=None):
    best = {}
    for c, mini in cases():
        if sid and sid != c["sid"]:
            continue
        label = reference(c)
        keep = label > 0
        guard = keep if sid else separate(keep, mini)
        for y, x in regions(keep):
            r = np.s_[y : y + 256, x : x + 256]
            if (keep[r] & ~guard[r]).any():
                continue
            counts = np.bincount(label[r].ravel(), minlength=3)
            if min(counts[1:]) == 0:
                continue
            rank = (-int(min(counts[1:])), c["sid"], y, x)
            obj = c["scroll"]
            if obj not in best or rank < best[obj][0]:
                best[obj] = (rank, c, r)
    return best


def field(worst=None):
    reader = worst["reader"] if worst else "ink_9um"
    with (RESULTS / "field.csv").open() as f:
        records = {
            (r["sid"], r["method"]): r
            for r in csv.DictReader(f)
            if r["subset"] == "full" and r["reader"] == reader
        }
    chosen = choose(worst["sid"] if worst else None)
    if len(chosen) != (1 if worst else 4):
        raise ValueError("missing reference panel")
    bottom = 135 + 317 * len(chosen)
    page = Image.new("RGB", (1410, bottom + 65), DARK)
    pen = ImageDraw.Draw(page)
    pen.text(
        (18, 10),
        f"Post hoc   /   Largest static AP loss across full windows: {reader}"
        if worst
        else "OneSheet Field   /   ink_9um on four scrolls",
        font_size=30,
        fill=LIGHT,
    )
    pen.text(
        (19, 53),
        (
            "Tile with most minority labels in this view."
            if worst
            else "Each row maximizes minority-label support outside Mini context."
        )
        + " Shared 1-99% display range per row. Navy = unscored.",
        font_size=18,
        fill=MUTED,
    )
    for j, name in enumerate(
        ["Reference", "FP32", "Static INT8", "DynConv INT8", "DynConv calls"]
    ):
        pen.text((18 + 276 * j, 89), name, font_size=20, fill=GREEN)
    sources = []
    for i, (obj, ((_, sid, y, x), c, r)) in enumerate(chosen.items()):
        label = reference(c)
        ref = label[r]
        keep = label > 0
        # Preserve row-major support order without reconstructing the full prediction map.
        sample = np.zeros_like(keep)
        sample[r] = True
        values = scores(reader, sid, c["n"])[:, sample[keep]]
        a = np.zeros((3, 256, 256), "f4")
        a[:, ref > 0] = values
        lo, hi = np.percentile(values, [1, 99])
        images = [Image.fromarray(PALETTE[ref])]
        images.extend(
            patch(np.clip(255 * (p - lo) / (hi - lo), 0, 255).astype("u1"), ref > 0)
            for p in a
        )
        threshold = float(records[sid, "dynconv"]["threshold"])
        decision, fp, miss = calls(ref, a[2], threshold)
        images.append(decision)
        top = 127 + 317 * i
        row, col = c["origin"][0] + y, c["origin"][1] + x
        sources.append(
            {
                "scroll": obj,
                "reader": reader,
                "sid": sid,
                "row": row,
                "col": col,
                "offset_yx": [y, x],
                "support": len(values[0]),
                "ink": int((ref == 2).sum()),
                "display_range": [float(lo), float(hi)],
            }
        )
        pen.text(
            (18, top),
            f"PHerc{obj}   /   {sid}   /   native ({row}, {col})",
            font_size=18,
            fill=LIGHT,
        )
        for j, img in enumerate(images):
            left = 18 + 276 * j
            page.paste(img, (left, top + 24))
            if j in (1, 2, 3):
                row_data = records[sid, METHODS[j - 1]]
                text = f"Full view AP  {float(row_data['ap']):.5f}"
            elif j == 0:
                text = f"{len(values[0]):,} scored here"
            else:
                text = f"{fp:,} FP / {miss:,} misses here"
            pen.text((left, top + 284), text, font_size=16, fill=MUTED)
    pen.text(
        (18, bottom),
        "Right: orange = false ink, violet = missed ink. Each threshold is set at 80% recall on the entire view, not on this crop.",
        font_size=17,
        fill=MUTED,
    )
    pen.text(
        (18, bottom + 29),
        "All inputs and tiling identical across the three CPU exports. Counts are annotated pixels, not letters.",
        font_size=17,
        fill=MUTED,
    )
    page.save(RESULTS / ("field-worst.png" if worst else "field.png"))
    return sources


def fusion_panel(native):
    from fusion import READERS, WEIGHTS, mix
    from fusion_score import native_scores

    weights = json.loads(WEIGHTS.read_text())
    prefix = "fusion-native" if native else "fusion"
    with (RESULTS / (prefix + ".csv")).open() as f:
        records = {(r["sid"], r["model"]): r for r in csv.DictReader(f)}
    page = Image.new("RGB", (1410, 1468), DARK)
    pen = ImageDraw.Draw(page)
    mode = "384px native (supplementary)" if native else "256px DynConv"
    pen.text((18, 10), "OneSheet Fusion   /   " + mode, font_size=30, fill=LIGHT)
    pen.text(
        (18, 53),
        "Same four Field crops. Orange = false ink, violet = missed ink, cream = detected ink, navy = unscored.",
        font_size=18,
        fill=MUTED,
    )
    for j, name in enumerate(
        ("Reference", "Argus V3", "Equal five", "Single-scan fit", "Two-scan fit")
    ):
        pen.text((18 + 276 * j, 89), name, font_size=20, fill=GREEN)
    for i, (obj, ((_, sid, y, x), c, r)) in enumerate(choose().items()):
        label = reference(c)
        keep = label > 0
        ref = label[r]
        sample = np.zeros_like(keep)
        sample[r] = True
        idx = sample[keep]
        if native:
            p = native_scores(c, keep, False)[:, idx]
        else:
            p = [scores(k, sid, c["n"])[METHODS.index("dynconv"), idx] for k in READERS]
        top = 127 + 317 * i
        row, col = c["origin"][0] + y, c["origin"][1] + x
        pen.text(
            (18, top),
            f"PHerc{obj}   /   {sid}   /   native ({row}, {col})",
            font_size=18,
            fill=LIGHT,
        )
        page.paste(Image.fromarray(PALETTE[ref]), (18, top + 24))
        pen.text(
            (18, top + 284),
            f"{int((ref == 2).sum()):,} ink pixels here",
            font_size=16,
            fill=MUTED,
        )
        for j, (name, values) in enumerate(
            [
                ("argus_v3", p[0]),
                ("mean5", mix(p, [0.2] * 5)),
                ("single", mix(p, weights["single"])),
                ("dual", mix(p, weights["dual"])),
            ],
            start=1,
        ):
            a = np.zeros(ref.shape, "f4")
            a[ref > 0] = values
            img, fp, miss = calls(ref, a, float(records[sid, name]["threshold"]))
            left = 18 + 276 * j
            page.paste(img, (left, top + 24))
            pen.text(
                (left, top + 284),
                f"{fp:,} FP / {miss:,} misses here",
                font_size=16,
                fill=MUTED,
            )
    pen.text(
        (18, 1403),
        "Each threshold is set at 80% recall on the entire view. Counts are local; the fit can lose on an individual crop.",
        font_size=17,
        fill=MUTED,
    )
    pen.text(
        (18, 1432),
        "The two fits use identical sets of five readers. Only the supervised sites on PHerc0814 differ.",
        font_size=17,
        fill=MUTED,
    )
    page.save(RESULTS / (prefix + ".png"))


def rectina_panel():
    """Compare like with like: matched readers on the left, export fidelity on the right."""
    paired = json.loads((RESULTS / "placement.json").read_text())["accuracy"]
    exports = json.loads((RESULTS / "rectina.json").read_text())
    page = Image.new("RGB", (1400, 780), DARK)
    pen = ImageDraw.Draw(page)

    def text(x, y, value, color=LIGHT, size=21):
        pen.text((x, y), value, font_size=size, fill=color, anchor="lt")

    text(32, 28, "OneSheet   /   Rectina on four scrolls", size=38)
    text(
        32,
        88,
        "Eight public CT windows   /   15,679,236 annotated positions   /   CPU only   /   No test-time augmentation",
        MUTED,
    )
    pen.line((32, 135, 1368, 135), fill="#43585f", width=2)
    text(32, 166, "How often did a blank score as ink?", size=28)
    text(
        32,
        212,
        "At 80% ink recall. Lower is better. Both FP32, 384px / stride 192.",
        MUTED,
        18,
    )
    text(32, 267, "PHerc", MUTED, 18)
    text(492, 267, "Reader V3", LIGHT, 18)
    text(625, 267, "M6", GREEN, 18)
    groups = {**paired["per_object"], "Equal scroll": paired["equal_object"]}
    limit = (
        np.ceil(10 * max(q["fpr"] for g in groups.values() for q in g.values())) / 10
    )
    for i, (label, group) in enumerate(groups.items()):
        y = 316 + i * 67
        text(32, y + 6, label, GREEN if i == 4 else LIGHT, 19)
        for j, n in enumerate(("reader_v3", "m6")):
            v = group[n]["fpr"]
            color = GREEN if j else LIGHT
            start = y + j * 18
            pen.rectangle(
                (169, start, 169 + round(v * 290 / limit), start + 11), fill=color
            )
            text(492 + 133 * j, y + 5, f"{v:.2%}", color, 20)
    text(169, 648, "0%", MUTED, 17)
    text(429, 648, f"{limit:.0%}", MUTED, 17)
    pen.line((169, 638, 459, 638), fill=MUTED)
    pen.line((731, 165, 731, 676), fill="#43585f", width=2)
    text(765, 166, "What changed with Lite INT8?", size=28)
    text(
        765, 212, "Mean absolute difference from each model's own FP32 run.", MUTED, 18
    )
    for x, title in zip(
        (765, 890, 1018, 1195), ("Model", "Tile", "AP gap", "Blank FPR gap")
    ):
        text(x, 267, title, MUTED, 18)
    for i, (name, size) in enumerate((("m4", 256), ("m5", 128), ("m6", 384))):
        row = exports[name]["full"]["equal_scroll"]["dynconv"]
        y = 321 + 67 * i
        text(765, y, name.upper())
        text(890, y, f"{size}px")
        text(1018, y, f"{row['abs_ap']:.5f}", GREEN)
        text(1195, y, f"{100 * row['abs_fpr']:.3f} pp", GREEN)
    text(765, 533, "Different grid from the left: Lite uses a 75% stride.", MUTED, 19)
    text(
        765,
        569,
        "Scores are paired within each model, not across tile sizes.",
        MUTED,
        19,
    )
    text(
        765,
        625,
        "Try another recall in the kit:  rectina_counts.py --recall .90",
        GREEN,
        18,
    )
    pen.line((32, 697, 1368, 697), fill="#43585f", width=2)
    text(
        32,
        725,
        "Mean of views per scroll, then equal scrolls. Public references, not a blind test or evidence of readable letters.",
        MUTED,
        20,
    )
    page.save(RESULTS / "rectina.png")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("collection", choices=["portable", "field", "fusion", "rectina"])
    mode = cli.parse_args().collection
    if mode == "portable":
        port()
    elif mode == "rectina":
        rectina_panel()
    elif mode == "fusion":
        fusion_panel(False)
        fusion_panel(True)
    else:
        report = json.loads((RESULTS / "field.json").read_text())
        examples = {"fixed": field(), "post_hoc": field(report["worst_static"])[0]}
        (RESULTS / "field-examples.json").write_text(
            json.dumps(examples, indent=2) + "\n"
        )
