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


def panel(file, scale):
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
    big = image.repeat(scale, 0).repeat(scale, 1)
    wide = pieces.repeat(scale, 0).repeat(scale, 1)
    edge = np.zeros(wide.shape, bool)
    edge[1:] |= wide[1:] != wide[:-1]
    edge[:, 1:] |= wide[:, 1:] != wide[:, :-1]
    big[edge & ok.repeat(scale, 0).repeat(scale, 1)] = 25
    return Image.fromarray(big)


def main(files, out, font, scale):
    panels = [panel(f, scale) for f in files]
    bold = ImageFont.truetype(font, 26)
    gap, top = 30, 44
    width = sum(p.width for p in panels) + gap * (len(panels) - 1)
    height = top + max(p.height for p in panels)
    sheet = Image.new("RGB", (width, height + 60), "white")
    draw, x = ImageDraw.Draw(sheet), 0
    for file, p in zip(files, panels):
        draw.text((x + 6, 8), file.stem, font=bold, fill="black")
        sheet.paste(p, (x, top))
        x += p.width + gap
    x, y = 6, height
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
    cli.add_argument("--scale", type=int, default=3)
    a = cli.parse_args()
    main(a.maps, a.out, a.font, a.scale)
