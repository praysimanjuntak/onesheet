"""Draw meshes judged by wraps_check.py: the turn each vertex lies on, and the outlines of the pieces."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

COLOURS = {
    0: (92, 178, 112),
    -1: (245, 196, 66),
    1: (86, 150, 214),
    -2: (214, 96, 86),
    2: (160, 110, 200),
}
NAMES = [
    "main sheet",
    "one turn further in",
    "one turn further out",
    "two or more turns off",
]
SCALE = 3


def panel(file):
    with np.load(file) as d:
        sheet, pieces, ok = d["sheet"], d["pieces"], d["ok"]
    seen = np.isfinite(sheet)
    value, count = np.unique(sheet[seen], return_counts=True)
    sheet = sheet - value[count.argmax()]
    image = np.full((*ok.shape, 3), 255, np.uint8)
    image[ok] = 170
    for step in np.unique(sheet[seen]):
        image[sheet == step] = COLOURS.get(int(np.clip(step, -2, 2)))
    cut = ok & (pieces < 0)
    image[cut] = (image[cut] * 0.4 + 255 * 0.6).astype(np.uint8)
    big = image.repeat(SCALE, 0).repeat(SCALE, 1)
    wide = pieces.repeat(SCALE, 0).repeat(SCALE, 1)
    edge = np.zeros(wide.shape, bool)
    edge[1:] |= wide[1:] != wide[:-1]
    edge[:, 1:] |= wide[:, 1:] != wide[:, :-1]
    big[edge & ok.repeat(SCALE, 0).repeat(SCALE, 1)] = 25
    return Image.fromarray(big)


def main(files, out, font):
    panels = [panel(f) for f in files]
    bold = ImageFont.truetype(font, 26)
    width = max(p.width for p in panels)
    rows = [44 + p.height for p in panels]
    sheet = Image.new("RGB", (width, sum(rows) + 60), "white")
    draw, y = ImageDraw.Draw(sheet), 0
    for file, p in zip(files, panels):
        draw.text((6, y + 8), file.stem, font=bold, fill="black")
        sheet.paste(p, (0, y + 44))
        y += 44 + p.height
    x = 6
    for colour, name in zip([COLOURS[k] for k in (0, -1, 1, -2)], NAMES):
        draw.rectangle((x, y + 18, x + 26, y + 44), fill=colour, outline=(60, 60, 60))
        draw.text((x + 36, y + 14), name, font=bold, fill="black")
        x += 36 + int(draw.textlength(name, font=bold)) + 34
    sheet.save(out, quality=88)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("maps", type=Path, nargs="+", help="NPZ files of wraps_check.py")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--font", default="/System/Library/Fonts/Supplemental/Arial.ttf")
    a = cli.parse_args()
    main(a.maps, a.out, a.font)
