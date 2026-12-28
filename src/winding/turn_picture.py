"""One whole turn of several spiral fits, one row each, from the views of fit_views.py --through --length 20000.

Above the scan on the sheet, below the same sheet cut in the slice. Both run once round the scroll.

uv run turn_picture.py 10343 out.jpg "Fit from hand-checked patches=checked.npz" "Fit from ours=ours.npz"
"""

import argparse

import numpy as np
from PIL import Image, ImageDraw, ImageFont

MM = 0.0096  # millimetres a voxel
WIDTH, DEPTH = 4200, 140  # pixels of the picture, voxels to each side in the cut
YELLOW = (255, 210, 63)


def grey(values, low, high):
    return Image.fromarray((np.clip((values - low) / (high - low), 0, 1) * 255).astype("u1"))


def row(name, data, z, scale):
    surface, cut, ct = (data[f"{key}_{z}"] for key in ("surface", "cut", "ct"))
    height, length = surface.shape
    wide = int(length * scale)
    above = grey(surface, *np.percentile(surface[surface > 0], (1, 99.5)))
    above = above.resize((wide, int(height * scale)), Image.LANCZOS)
    middle = len(cut) // 2  # the cut has two samples a voxel
    below = grey(cut[middle - DEPTH : middle + DEPTH + 1], *np.percentile(ct, (1, 99.7)))
    below = below.resize((wide, int(1.6 * DEPTH * scale)), Image.LANCZOS)
    out = Image.new("RGB", (WIDTH, above.height + below.height + 68), "white")
    draw = ImageDraw.Draw(out)
    text = f"{name}: one turn, {length * MM:.0f} x {height * MM:.1f} mm"
    draw.text((4, 4), text, fill=(20, 20, 20), font=ImageFont.load_default(size=36))
    out.paste(above, (0, 50))
    out.paste(below, (0, 54 + above.height))
    y = 54 + above.height + below.height // 2
    draw.line([(0, y), (wide, y)], fill=YELLOW, width=3)
    return out


def main(z, out, fits):
    fits = [fit.split("=", 1) for fit in fits]
    views = [(name, np.load(file)) for name, file in fits]
    scale = WIDTH / max(data[f"surface_{z}"].shape[1] for _, data in views)
    rows = [row(name, data, z, scale) for name, data in views]
    picture = Image.new("RGB", (WIDTH, sum(r.height for r in rows)), "white")
    y = 0
    for r in rows:
        picture.paste(r, (0, y))
        y += r.height
    picture.save(out, quality=84)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    cli.add_argument("z", type=int)
    cli.add_argument("out")
    cli.add_argument("fits", nargs="+", metavar="NAME=views.npz")
    main(**vars(cli.parse_args()))
