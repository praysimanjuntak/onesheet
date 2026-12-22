"""Switches found per false alarm on the added patches, and markers on reviewed surface."""

import json
from pathlib import Path

from PIL import Image, ImageDraw

from field_panels import DARK, GREEN, LIGHT, MUTED
from slip_panel import BAD, TRACK

OUT = Path("results")


def main():
    step, bands, old, sheetfit, union = (
        json.loads((OUT / f"{k}.json").read_text())
        for k in ("step", "step-bands", "slip-followup", "sheetfit", "union")
    )
    image = Image.new("RGB", (1240, 800), DARK)
    pen = ImageDraw.Draw(image)

    def text(x, y, msg, size=20, color=LIGHT):
        pen.text((x, y), msg, fill=color, font_size=size)

    def bar(x, y, width, share, color, label):
        pen.rounded_rectangle((x, y + 4, x + width, y + 23), radius=5, fill=TRACK)
        pen.rounded_rectangle(
            (x, y + 4, x + round(width * share), y + 23), radius=5, fill=color
        )
        text(x + width + 17, y, label, 21, color)

    text(30, 18, "OneSheet v0.15   /   More sheet switches, fewer false markers", 33)
    text(
        31,
        73,
        "PHercParis4    /    SwitchBench-natural v1, 162 added meshes    /    cutoff fixed on the other 75 before scoring",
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
        ("OneSheet v0.11", step["released_as_published"], LIGHT),
        ("OneSheet v0.15 strict", step["strict"]["kept"], GREEN),
        ("OneSheet v0.15 review", step["review"]["kept"], GREEN),
    ]
    for i, (name, r, color) in enumerate(rows):
        y = 178 + i * 51
        text(32, y, name, 22, color)
        bar(358, y, 330, r["hits"] / 100, color, str(r["hits"]))
        bar(822, y, 280, r["fa_per_100mm"] / 0.8, color, f"{r['fa_per_100mm']:.2f}")
    pen.line((32, 500, 1208, 500), fill=TRACK, width=2)
    text(32, 524, "Where every marker is counted as false", 26)
    text(
        32,
        566,
        f"Three human-reviewed bands, {bands['area_cm2']:.0f} square cm. Markers raised on them:",
        19,
        MUTED,
    )
    top = sum(bands["released_at_19"].values())
    for i, (name, n, color) in enumerate(
        [
            ("OneSheet v0.11", top, LIGHT),
            ("OneSheet v0.15 strict", sum(bands["strict"]["markers"].values()), GREEN),
            ("OneSheet v0.15 review", sum(bands["review"]["markers"].values()), GREEN),
        ]
    ):
        y = 606 + i * 43
        text(32, y, name, 22, color)
        bar(358, y, 744, n / top, color, str(n))
    text(
        32,
        742,
        "Half of the switches are still missed, mostly gradual ones. A marker is a place to look, not a repair.",
        19,
        BAD,
    )
    text(
        32,
        771,
        "Answer key and scorer: Colin Mark Robinson / SwitchBench. Normals, density and bands: Vesuvius Challenge.",
        16,
        MUTED,
    )
    image.save(OUT / "step.png")


if __name__ == "__main__":
    main()
