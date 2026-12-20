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
