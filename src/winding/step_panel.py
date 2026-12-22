"""Switches found per false alarm on the added patches, for six detectors."""

import json
from pathlib import Path

from PIL import Image, ImageDraw

from field_panels import DARK, GREEN, LIGHT, MUTED
from slip_panel import BAD, TRACK

OUT = Path("results")


def main():
    trust, old, sheetfit, union = (
        json.loads((OUT / f"{k}.json").read_text())
        for k in ("trust", "slip-followup", "sheetfit", "union")
    )
    image = Image.new("RGB", (1240, 590), DARK)
    pen = ImageDraw.Draw(image)

    def text(x, y, msg, size=20, color=LIGHT):
        pen.text((x, y), msg, fill=color, font_size=size)

    def bar(x, y, width, share, color, label):
        pen.rounded_rectangle((x, y + 4, x + width, y + 23), radius=5, fill=TRACK)
        pen.rounded_rectangle(
            (x, y + 4, x + round(width * share), y + 23), radius=5, fill=color
        )
        text(x + width + 17, y, label, 21, color)

    text(
        30,
        18,
        "OneSheet v0.16   /   Sheet switches found on meshes it was not tuned on",
        33,
    )
    text(
        31,
        73,
        "PHercParis4    /    SwitchBench-natural v1, 162 added meshes    /    rule and cutoff fixed on other meshes first",
        21,
        MUTED,
    )
    text(32, 135, "Detector", 20, MUTED)
    text(357, 135, "Switches found, of 156", 20, MUTED)
    text(822, 135, "False alarms / 100 mm", 20, MUTED)
    rows = [
        ("tifxyz-doctor (any cue)", old["doctor"]["new"], MUTED),
        ("sheetfit (frozen)", sheetfit["sheetfit"]["new"], MUTED),
        (
            "sheet-guard (CT + geometry)",
            union["ct_geometry"]["sheet_guard"]["new"],
            MUTED,
        ),
        ("OneSheet v0.11", old["19"]["new"], LIGHT),
        ("OneSheet v0.16 strict", trust["strict"]["new"]["v0.16"], GREEN),
        ("OneSheet v0.16 review", trust["review"]["new"]["v0.16"], GREEN),
    ]
    for i, (name, r, color) in enumerate(rows):
        y = 178 + i * 51
        text(32, y, name, 22, color)
        bar(358, y, 330, r["hits"] / 100, color, str(r["hits"]))
        bar(822, y, 280, r["fa_per_100mm"] / 0.8, color, f"{r['fa_per_100mm']:.2f}")
    text(
        32,
        506,
        "Half of the switches are still missed, mostly gradual ones. A marker is a place to look, not a repair.",
        19,
        BAD,
    )
    text(
        32,
        548,
        "Answer key and scorer: Colin Mark Robinson / SwitchBench. Normals, density and meshes: Vesuvius Challenge.",
        16,
        MUTED,
    )
    image.save(OUT / "step.png")


if __name__ == "__main__":
    main()
