"""One plot for the public scorer, another measure for actual breaks in paths."""

import json
from pathlib import Path

from PIL import Image, ImageDraw

from field_panels import DARK, GREEN, LIGHT, MUTED

OUT = Path("results")
BAD = "#ffab7b"
TRACK = "#2a3b45"


def main():
    trial = json.loads((OUT / "slip-followup.json").read_text())
    paired = json.loads((OUT / "sheetfit.json").read_text())
    primary = json.loads((OUT / "slip.json").read_text())["10"]
    key = str(trial["chosen"])
    cuts = trial[key]["cuts"]
    image = Image.new("RGB", (1240, 746), DARK)
    pen = ImageDraw.Draw(image)

    def text(x, y, msg, size=20, color=LIGHT):
        pen.text((x, y), msg, fill=color, font_size=size)

    text(30, 18, "OneSheet   /   Where does a traced surface change sheets?", 33)
    text(
        31,
        73,
        "PHercParis4    /    SwitchBench-natural v1    /    Added subset: 162 meshes, 156 switches, 8.52 m of clean runs",
        21,
        MUTED,
    )
    text(32, 140, "Detector", 20, MUTED)
    text(327, 140, "Events found within 1 mm", 20, MUTED)
    text(792, 140, "False alarms / 100 mm", 20, MUTED)
    for i, (name, r, color) in enumerate(
        [
            ("tifxyz-doctor (any cue)", trial["doctor"]["new"], MUTED),
            ("sheetfit (frozen)", paired["sheetfit"]["new"], MUTED),
            ("OneSheet (cutoff " + key + ")", paired["onesheet"]["new"], GREEN),
        ]
    ):
        y = 193 + i * 59
        text(32, y, name, 23, color)
        for x, width, value, scale, string in [
            (328, 310, r["hits"], 60, str(r["hits"]) + " / 156"),
            (792, 292, r["fa_per_100mm"], 0.6, f"{r['fa_per_100mm']:.3f}"),
        ]:
            pen.rounded_rectangle((x, y + 4, x + width, y + 23), radius=5, fill=TRACK)
            pen.rounded_rectangle(
                (x, y + 4, x + round(width * value / scale), y + 23),
                radius=5,
                fill=color,
            )
            text(x + width + 17, y, string, 21, color)
    text(
        32,
        384,
        f"The original 10-voxel setting failed the false-alarm target: {primary['false_alarms']['per_100mm']:.2f} / 100 mm on the full set.",
        21,
        BAD,
    )
    text(
        32,
        422,
        "Follow-up: the cutoff uses v0 clean runs. Aggregate scores were already visible. The false-alarm intervals overlap.",
        19,
        MUTED,
    )
    pen.line((32, 479, 1208, 479), fill=TRACK, width=2)
    text(32, 507, "A nearby alarm is not a repair", 26)
    text(32, 556, "Full set    /    237 meshes, 213 counted switches", 19, MUTED)
    for i, (value, label) in enumerate(
        [
            (trial[key]["pooled"]["hits"], "events with an alarm nearby"),
            (cuts["events_cut_any"], "events with a cut on the transition"),
            (
                cuts["clean_runs_split"],
                f"clean runs split out of {cuts['clean_runs']:,}",
            ),
        ]
    ):
        x = 32 + 401 * i
        text(x, 595, str(value), 42, GREEN if i != 2 else BAD)
        text(x, 654, label, 19)
    text(
        32,
        705,
        "Source: Colin Mark Robinson / SwitchBench, mstege / sheetfit, Vesuvius Challenge / Lasagna. All three alarm sets rescored with the same kit.",
        16,
        MUTED,
    )
    image.save(OUT / "slip.png")


if __name__ == "__main__":
    main()
