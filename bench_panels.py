"""Show all Mini examples, and one training center per Halo mesh."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from bench import ROOT
from bench_data import MINI
from duet_panels import target
from halo import PLAN, load, window

RESULTS = Path("results")


def stretch(a):
    low, high = np.percentile(a, [1, 99])
    return Image.fromarray(np.clip((a - low) * 255 / (high - low), 0, 255).astype("u1"))


def board(width, height, title, description, headers, step):
    image = Image.new("RGB", (width, height), "#10191e")
    draw = ImageDraw.Draw(image)
    draw.text((18, 10), title, fill="#f1ecdf", font_size=29)
    draw.text((19, 52), description, fill="#bdcbd0", font_size=17)
    for j, h in enumerate(headers):
        draw.text((18 + j * step, 90), h, fill="#8dd9d0", font_size=19)
    return image, draw


def bench():
    root = MINI / ROOT
    reports = json.loads((RESULTS / "bench-lite.json").read_text())["models"]
    cases = json.loads((root / "cases.json").read_text())
    width = 190
    page, draw = board(
        1356,
        122 + len(cases) * 218,
        "OneSheet Bench Mini   /   Five public CPU readers on the same CT",
        "Eight class-enriched crops, not a leaderboard. Navy = unscored. Brighter = more ink. Per-panel 1-99% stretch for display. Numbers are chip AP.",
        [
            "CT center",
            "Reference",
            "Argus V3",
            "Reader V3",
            "Reader V4",
            "Scribble PU",
            "Ink 9um",
        ],
        width,
    )
    for i, c in enumerate(cases):
        name = c["sid"] + ".npy"
        y = 122 + 218 * i
        draw.text(
            (18, y), f"PHerc{c['scroll']}  /  {c['sid']}", fill="#f1ecdf", font_size=16
        )
        page.paste(
            stretch(np.load(root / "ct" / name)[8]).resize((182, 182)), (18, y + 22)
        )
        page.paste(
            target(np.load(root / "labels" / name)).resize(
                (182, 182), Image.Resampling.NEAREST
            ),
            (18 + width, y + 22),
        )
        for j, (model, report) in enumerate(reports.items(), 2):
            row = report["views"][i]
            if row["sid"] != c["sid"]:
                raise ValueError("wrong benchmark row")
            left = 18 + width * j
            draw.text((left, y), f"{row['ap']:.4f}", fill="#f1ecdf", font_size=16)
            page.paste(
                stretch(np.load(root / model / name)).resize((182, 182)), (left, y + 22)
            )
    page.save(RESULTS / "bench-mini.png")


def precision():
    root = MINI / ROOT
    report = json.loads((RESULTS / "bench-precision.json").read_text())
    cases = json.loads((root / "cases.json").read_text())
    step = 152
    page, pen = board(
        1700,
        122 + 182 * len(cases),
        "OneSheet Bench Mini   /   Does INT8 keep the same strokes?",
        "Left: FP32. Right: INT8. AP per chip. Shared 1-99% display stretch within each pair. Navy = unscored reference. Selected for label coverage, not performance.",
        ["Reference"],
        step,
    )
    for j, title in enumerate(
        ["Argus V3", "Reader V3", "Reader V4", "Scribble PU", "Ink 9um"]
    ):
        pen.text((18 + step * (2 * j + 1), 90), title, font_size=19, fill="#8dd9d0")
    for i, c in enumerate(cases):
        y = 122 + 182 * i
        file = c["sid"] + ".npy"
        sid = c["sid"]
        short = sid[-6:] if sid.isdigit() else sid.split("_")[0]
        pen.text((18, y), c["scroll"] + " / " + short, font_size=15, fill="#f1ecdf")
        page.paste(
            target(np.load(root / "labels" / file)).resize(
                (144, 144), Image.Resampling.NEAREST
            ),
            (18, y + 22),
        )
        for j, (name, rows) in enumerate(report.items()):
            row = rows["views"][i]
            if row["sid"] != c["sid"]:
                raise ValueError("wrong paired view")
            pair = stretch(
                np.hstack(
                    [
                        np.load(root / (name + "_fp32") / file),
                        np.load(root / name / file),
                    ]
                )
            )
            for k, method in enumerate(("fp32", "int8")):
                x = 18 + step * (1 + j * 2 + k)
                pen.text(
                    (x, y),
                    f"{method.upper()}   {row[method]['ap']:.4f}",
                    font_size=15,
                    fill="#f1ecdf",
                )
                page.paste(
                    pair.crop((k * 256, 0, (k + 1) * 256, 256)).resize((144, 144)),
                    (x, y + 22),
                )
    page.save(RESULTS / "bench-precision.png")


def errors():
    from bench_onnx import CHIP, EXTRA, recall_counts

    root = MINI / ROOT
    labels = np.load(root / "labels" / CHIP)
    keep = labels > 0
    maps = [np.load(EXTRA), np.load(root / "ink_9um" / CHIP)]
    counts = [recall_counts(labels[keep] == 2, m[keep]) for m in maps]
    a, b = counts
    if a["tp"] != b["tp"]:
        raise ValueError("unmatched recall")
    p, q = [m >= c["threshold"] for m, c in zip(maps, counts, strict=True)]
    added, removed = (labels == 1) & q & ~p, (labels == 1) & p & ~q
    delta = np.full((*labels.shape, 3), [17, 27, 32], dtype="u1")
    delta[labels == 2] = [53, 65, 69]
    delta[added], delta[removed] = [255, 158, 92], [127, 221, 205]
    r = np.corrcoef(maps[0][keep], maps[1][keep])[0, 1]
    page, draw = board(
        1168,
        465,
        f"Same ink recall, {b['fp'] - a['fp']:,} more false positives   /   ink_9um",
        f"PHerc0841 / 20260220213127 / (2944, 2752)    ONNX CPU, r = {r:.4f}. Worst AP loss of 40 Mini pairs, selected after scoring.",
        ["Reference", "FP32 calls", "INT8 calls", "Changed blank calls"],
        286,
    )
    images = [
        target(labels),
        target(np.where(keep, p.astype("u1") + 1, 0)),
        target(np.where(keep, q.astype("u1") + 1, 0)),
        Image.fromarray(delta),
    ]
    for j, im in enumerate(images):
        page.paste(im.resize((274, 274), Image.Resampling.NEAREST), (18 + 286 * j, 122))
    draw.text(
        (18, 405),
        f"{(labels == 2).sum():,} ink / {(labels == 1).sum():,} blank",
        font_size=16,
        fill="#f1ecdf",
    )
    for j, c in enumerate(counts, 1):
        draw.text(
            (18 + j * 286, 405),
            f"{c['tp']:,} true / {c['fp']:,} false",
            font_size=16,
            fill="#f1ecdf",
        )
    draw.text(
        (876, 405), f"+{added.sum():,} false positives", font_size=16, fill="#ff9e5c"
    )
    draw.text(
        (876, 429), f"-{removed.sum():,} false positives", font_size=16, fill="#7fddcd"
    )
    draw.text(
        (18, 435),
        "White = ink. Each map thresholded at 80% recall on the raw scores. Counts are pixels, not strokes.",
        font_size=16,
        fill="#bdcbd0",
    )
    page.save(RESULTS / "bench-errors.png")


def training():
    page, draw = board(
        1190,
        1076,
        "OneSheet Halo   /   More context, identical supervision budgets",
        "Only the outlined 128px center is supervised. White = ink, black = blank, navy = ignored. One median exchange count per mesh.",
        ["384px field", "128px center", "Drop uncertain V4", "Drop fine-opposed V4"],
        290,
    )
    for k, sid in enumerate(PLAN["centers"]):
        d = load(sid)
        changes = ((d["uncertain"] > 0) & (d["opposing_fine"] == 0)).sum((1, 2))
        i = np.argsort(changes, kind="stable")[len(changes) // 2]
        row, col = d["origin_yx"][i]
        y = 119 + 318 * k
        draw.text(
            (18, y),
            f"PHerc0814   /   {sid}      center row {row}, col {col}      {changes[i]:,} locations exchanged per mask",
            fill="#f1ecdf",
            font_size=17,
        )
        ct = stretch(window(d, i)[8])
        center = ct.crop((128, 128, 256, 256))
        ct = ct.convert("RGB")
        ImageDraw.Draw(ct).rectangle((127, 127, 256, 256), outline="#8dd9d0", width=3)
        for j, image in enumerate(
            [ct, center, target(d["uncertain"][i]), target(d["opposing_fine"][i])]
        ):
            page.paste(
                image.resize(
                    (282, 282),
                    Image.Resampling.NEAREST if j > 1 else Image.Resampling.BILINEAR,
                ),
                (18 + 290 * j, y + 25),
            )
    page.save(RESULTS / "halo.png")


if __name__ == "__main__":
    bench()
    training()
    precision()
    errors()
