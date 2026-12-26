# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy", "tifffile", "numcodecs", "pillow"]
# ///
"""Picture of places where two unrollings part: the CT from the common point to their marks, and where follow_sheet.py goes.

places_panel.py OUT.jpg VOLUME PLACES.csv PLACE [PLACE ...]     (PLACES.csv as for follow_sheet.py)
"""

import csv
import re
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates

import follow_sheet as follow

ZOOM, HALF = (
    5,
    26,
)  # pixels per voxel, voxels shown on each side of the surface's middle
TEAL, SAND, MUTED, DARK = "#5fe0c8", "#f5efe0", "#9fb0b5", "#101a1f"
COLOURS = "#ffd166", "#ff8a70"


def main():
    out, root, places, *wanted = sys.argv[1:]
    size = float(re.search(r"([\d.]+)um", root)[1])
    level = max(0, round(np.log2(9.6 / size)))
    factor, micron = 2**level, size * 2**level
    volume, marks = follow.Volume(root, level), {}
    with open(places, newline="") as f:
        for r in csv.DictReader(f):
            point = np.array([float(r[c]) for c in "zyx"])
            point = (point - (factor - 1) / 2) / factor
            marks.setdefault(r["place"], {})[r["mark"]] = point
    names = [k for k in marks[wanted[0]] if k != "P"]
    before, length = int(250 / micron), int(2000 / micron)
    wide, tall = (before + length) * ZOOM, (2 * HALF + 1) * ZOOM
    page = Image.new("RGB", (wide + 72, len(wanted) * (tall + 60) + 116), DARK)
    pen = ImageDraw.Draw(page)
    title = "Two unrollings part. Where does the sheet go?"
    pen.text((36, 24), title, font_size=36, fill=SAND)
    x = 36
    text = "From the common point follow_sheet.py follows the papyrus (teal)."
    pen.text((x, 76), text, font_size=20, fill=MUTED)
    x += pen.textlength(text, font_size=20) + 30
    for name, colour in zip(names, COLOURS):
        pen.ellipse((x, 79, x + 18, 97), outline=colour, width=4)
        pen.text((x + 26, 76), name, font_size=20, fill=colour)
        x += 26 + pen.textlength(name, font_size=20) + 30
    for n, place in enumerate(wanted):
        start = marks[place]["P"]
        outward = (start - np.array(volume.shape) / 2) * (0, 1, 1)
        axes = follow.layers(volume, start, outward)
        ct = follow.cut(volume, start, axes)
        height, _ = follow.vote(ct)
        ends = {k: np.array(axes) @ (marks[place][k] - start) for k in names}
        way = np.mean([e[:2] for e in ends.values()], 0)
        way /= np.linalg.norm(way)
        along = np.arange(-before, length)
        i, j = (follow.MIDDLE + along * w / follow.STEP for w in way)
        line = map_coordinates(height, (i, j), order=1, mode="nearest")
        shown = [
            line[(along >= 0) & (along <= max(e[:2] @ way for e in ends.values()))]
        ]
        shown = np.concatenate([*shown, [e[2] for e in ends.values()]])
        middle = (shown.min() + shown.max()) / 2
        levels = np.arange(HALF, -HALF - 1, -1.0) + middle
        grid = [np.repeat(k[None], len(levels), 0) for k in (i, j)]
        depth = np.repeat(levels[:, None] + follow.DEEP, len(along), 1)
        image = map_coordinates(ct, (*grid, depth), order=1, cval=0)
        image = Image.fromarray(np.clip(image * 1.25, 0, 255).astype("u1"))
        top = 116 + n * (tall + 60) + 30
        page.paste(image.resize((wide, tall), Image.BICUBIC).convert("RGB"), (36, top))

        def at(step, up, top=top, middle=middle):
            across = top + tall / 2 - (up - middle) * ZOOM
            return 36 + (step + before + 0.5) * ZOOM, across

        far = max(e[:2] @ way for e in ends.values())
        path = [at(s, h) for s, h in zip(along, line) if 0 <= s <= far + 6]
        pen.line(path, fill=TEAL, width=4, joint="curve")
        x, y = at(0, 0)
        pen.ellipse((x - 9, y - 9, x + 9, y + 9), fill=SAND)
        for (_, end), colour in zip(ends.items(), COLOURS):
            x, y = at(end[:2] @ way, end[2])
            pen.ellipse((x - 11, y - 11, x + 11, y + 11), outline=colour, width=5)
        pen.text((36, top - 27), f"Place {place}", font_size=20, fill=SAND)
        bar = 500 / micron * ZOOM
        right, low = 36 + wide - 16, top + tall - 14
        pen.line((right - bar, low, right, low), fill=SAND, width=4)
        pen.text((right, low - 8), "0.5 mm", font_size=17, fill=SAND, anchor="rb")
        print(place, {k: e.round(1).tolist() for k, e in ends.items()}, flush=True)
    page.save(out, quality=90)


if __name__ == "__main__":
    main()
