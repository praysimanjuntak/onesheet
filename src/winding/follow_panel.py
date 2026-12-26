# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy", "tifffile", "numcodecs", "pillow"]
# ///
"""Picture for the pages: the CT along hand-traced fibres, and the surface follow_sheet.py finds from one point on each.

follow_panel.py OUT.jpg VOLUME FIBRES STARTS.json

STARTS.json is what follow_fibres.py wrote. The picture shows four of its starts, picked by rule: where the six runs
agree the ones at the lower quartile, the median and the upper quartile of the shorter walk, and the median of the others.
"""

import json
import re
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates

import follow_fibres
import follow_sheet as follow

ZOOM, HALF = 3, 34  # pixels per voxel, voxels shown on each side of the fibre
TEAL, SAND, MUTED, DARK = "#5fe0c8", "#f5efe0", "#9fb0b5", "#101a1f"


def pick(rows):
    rows = sorted(rows, key=lambda r: (min(r["mm"]), max(r["mm"])))
    sure = [r for r in rows if r["agreement"] >= 0.9]
    rest = [r for r in rows if r["agreement"] < 0.9]
    return [sure[int(q * (len(sure) - 1))] for q in (0.25, 0.5, 0.75)] + [
        rest[len(rest) // 2]
    ]


def strip(volume, points, at, micron, factor):
    """The CT along the fibre, straightened, and the height of the surface over the fibre."""
    start = points[at]
    outward = (start - np.array(volume.shape) / 2) * (0, 1, 1)
    axes = follow.layers(volume, start, outward)
    ct = follow.cut(volume, start, axes)
    height, _ = follow.vote(ct)
    reach = int(2200 / micron)
    fibre = points[max(0, at - reach) : at + reach + 1] - start
    u, v, h = (fibre @ a for a in axes)
    i, j = u / follow.STEP + follow.MIDDLE, v / follow.STEP + follow.MIDDLE
    levels = np.arange(HALF, -HALF - 1, -1.0)
    grid = [np.repeat(k[None], len(levels), 0) for k in (i, j)]
    image = map_coordinates(
        ct, (*grid, levels[:, None] + h[None] + follow.DEEP), order=1, cval=0
    )
    line = map_coordinates(height, (i, j), order=1, mode="nearest") - h
    inside = (np.abs(u) <= follow.REACH) & (np.abs(v) <= follow.REACH)
    return image, np.where(inside, line, np.nan), min(at, reach)


def main():
    out, root, fibres, starts = sys.argv[1:]
    size = float(re.search(r"([\d.]+)um", root)[1])
    level = max(0, round(np.log2(9.6 / size)))
    factor, micron = 2**level, size * 2**level
    volume = follow.Volume(root, level)
    chosen = pick(json.loads(Path(starts).read_text())["starts"])
    wide, tall = int(4400 / micron) * ZOOM, (2 * HALF + 1) * ZOOM
    page = Image.new("RGB", (wide + 72, 4 * (tall + 62) + 118), DARK)
    pen = ImageDraw.Draw(page)
    pen.text((36, 26), "How far one point carries", font_size=34, fill=SAND)
    text = "CT along four fibres that people traced by hand (dashed), and the surface found from the marked point alone (teal)."
    pen.text((36, 74), text, font_size=20, fill=MUTED)
    for n, row in enumerate(chosen):
        points = follow_fibres.path(Path(fibres) / row["fibre"], factor)
        at = round(float(row["along"]) / factor)
        image, line, middle = strip(volume, points, at, micron, factor)
        top = 118 + n * (tall + 62) + 30
        left = 36 + wide // 2 - middle * ZOOM
        ct = Image.fromarray(np.clip(image * 1.3, 0, 255).astype("u1"))
        ct = ct.resize((image.shape[1] * ZOOM, tall), Image.BICUBIC)
        page.paste(ct.convert("RGB"), (left, top))
        half = top + tall // 2
        for x in range(left, left + image.shape[1] * ZOOM, 16):
            pen.line((x, half, x + 5, half), fill="#ff8a70", width=2)
        dots = [
            (left + k * ZOOM + 1, half - y * ZOOM)
            for k, y in enumerate(line)
            if abs(y) <= HALF
        ]
        for a, b in pairwise(dots):
            if b[0] - a[0] <= 2 * ZOOM:
                pen.line((*a, *b), fill=TEAL, width=3)
        x = 36 + wide // 2
        pen.ellipse((x - 7, half - 7, x + 7, half + 7), outline=SAND, width=3)
        for mm in (-2, -1, 1, 2):
            k = x + mm * 1000 / micron * ZOOM
            pen.line((k, top + tall - 10, k, top + tall), fill=SAND, width=2)
            pen.text(
                (k, top + tall + 2), f"{abs(mm)} mm", MUTED, anchor="mt", font_size=15
            )
        forward, back = (min(v, 2.2) for v in row["mm"])
        agree = "agree" if row["agreement"] >= 0.9 else "do not agree"
        name = f"The six runs {agree}. On the fibre for {back:.1f} mm to the left and {forward:.1f} mm to the right"
        pen.text((36, top - 26), name, font_size=19, fill=SAND)
        print(name, row["fibre"], flush=True)
    page.save(out, quality=90)


if __name__ == "__main__":
    main()
