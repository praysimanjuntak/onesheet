"""Picture: fibres that people followed around the scroll, and the winding numbers of our patches along them.

results/fibres-long.json holds the path of both fibres and every patch within 4 voxels of them: turns along the
fibre, the patch's number, the turns between the patch's middle and this place, kept or left out, patch.
"""

import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.ndimage import gaussian_filter

RESULTS = Path("results")
CT = (
    "https://vesuvius-challenge-open-data.s3.dualstack.us-east-1.amazonaws.com/PHerc0332/volumes/"
    "20251211183505-2.399um-0.2m-78keV-masked.zarr/2"
)
DARK, LIGHT, MUTED, LEFT = "#101a1f", "#f5efe0", "#9fb0b5", "#e4604e"
HUES = [
    "#6ea6d8",
    "#86d9c9",
    "#f2c14e",
    "#e88bb3",
    "#a5d46a",
    "#f0905a",
    "#b79af0",
    "#5fd0ee",
    "#e8dfa0",
    "#7fe3a0",
]


def fibre(f):
    """Path (z y x), turns along it, and per meeting with a patch: turns, our number, right, kept."""
    at, number, off, kept, _ = np.array(f["hits"], float).T
    start = number - f["sense"] * off
    values, count = np.unique(start[kept > 0], return_counts=True)
    base = values[count.argmax()]
    level = f["sense"] * (start - base) + np.floor(at + 0.5)
    turns = np.array(f["turns"]) + 0.5
    if turns[-1] < turns[0]:  # let every fibre climb
        turns, at, level = -turns, -at - 1, -level - 1
    shift = np.floor(turns.min())
    return (
        np.array(f["zyx"]),
        turns - shift,
        at + 0.5 - shift,
        level - shift + 1,
        start == base,
        kept > 0,
    )


def cut(path, half):
    """The CT on a surface through the fibre, so the fibre lies in it at every point."""
    cy, cx = (path[:, 1:].min(0) + path[:, 1:].max(0)) / 2
    y, x = np.mgrid[int(cy) - half : int(cy) + half, int(cx) - half : int(cx) + half]
    knots = np.unique(path[::3].round(1), axis=0)
    z = LinearNDInterpolator(knots[:, 1:], knots[:, 0])(y, x)
    far = NearestNDInterpolator(knots[:, 1:], knots[:, 0])(y, x)
    z = gaussian_filter(np.where(np.isfinite(z), z, far), 6)
    k = np.rint(z).astype(int)
    chunk = np.stack([k // 128, y // 128, x // 128], -1).reshape(-1, 3)
    need, where = np.unique(chunk, axis=0, return_inverse=True)

    def load(c):
        for wait in (1, 4, 15, None):
            try:
                with urllib.request.urlopen(
                    f"{CT}/{c[0]}/{c[1]}/{c[2]}", timeout=60
                ) as r:
                    return np.frombuffer(r.read(), "u1").reshape(128, 128, 128)
            except OSError:
                if wait is None:
                    raise
                time.sleep(wait)

    out = np.zeros(k.size, "u1")
    with ThreadPoolExecutor(6) as pool:
        for i, block in enumerate(pool.map(load, need)):
            m = where.ravel() == i
            out[m] = block[k.ravel()[m] % 128, y.ravel()[m] % 128, x.ravel()[m] % 128]
    return out.reshape(k.shape), int(cy) - half, int(cx) - half


def main():
    data = json.loads((RESULTS / "fibres-long.json").read_text())
    first, second = fibre(data["PHerc0332"]), fibre(data["PHerc0139"])
    page = Image.new("RGB", (1400, 860), DARK)
    pen = ImageDraw.Draw(page)

    def text(x, y, value, colour=LIGHT, size=20, anchor="lt"):
        pen.text((x, y), value, font_size=size, fill=colour, anchor=anchor)

    text(
        36,
        28,
        "A person followed one fibre for almost nine turns. Our count climbs with it.",
        size=34,
    )
    text(
        36,
        78,
        "Every full turn along a fibre is one sheet further. The team traced these by hand; our tool never saw them.",
        MUTED,
    )

    path, turns, at, level, _, kept = first
    size, half = 680, 330
    image, y0, x0 = cut(path, half)
    low, high = np.percentile(image[image > 0], [2, 99.5])
    shade = (np.clip((image - low) / (high - low), 0, 1) * 165).astype("u1")
    page.paste(
        Image.fromarray(shade).resize((size, size), Image.LANCZOS).convert("RGB"),
        (36, 124),
    )
    spot = lambda p: (
        36 + (p[2] - x0) * size / (2 * half),
        124 + (p[1] - y0) * size / (2 * half),
    )
    line = [spot(p) for p in path]
    # The fibre leaves the counted heights for a while, so the line has a gap there.
    ends = np.flatnonzero(np.linalg.norm(np.diff(path, axis=0), axis=1) > 15) + 1
    for part in np.split(np.arange(len(line)), ends):
        pen.line([line[i] for i in part], fill="#c9d3d6", width=2)
    for i, t in enumerate(turns):
        near = kept & (np.abs(at - t) < 1e-3)
        if near.any():
            values, count = np.unique(level[near], return_counts=True)
            px, py = line[i]
            pen.ellipse(
                (px - 4, py - 4, px + 4, py + 4),
                fill=HUES[int(values[count.argmax()]) % len(HUES)],
            )
    text(
        36,
        814,
        "PHerc0332, cut along the fibre. In colour: our number, where we have a patch.",
        MUTED,
        17,
    )

    def stairs(left, top, width, height, data, title):
        _, turns, at, level, _, kept = data
        last = int(np.ceil(turns.max()))
        sx = lambda v: left + v / last * width
        sy = lambda v: top + height - (v - 0.5) / last * height
        text(left, top - 34, title, size=20)
        for n in range(1, last + 1):
            pen.rectangle((sx(n - 1), sy(n) - 5, sx(n), sy(n) + 5), fill="#2d4149")
            text(left - 12, sy(n), str(n), MUTED, 16, "rm")
            text(sx(n), top + height + 8, str(n), MUTED, 16, "mt")
        for flag, r in ((False, 3), (True, 4)):
            for a, v in zip(at[kept == flag], level[kept == flag]):
                colour = HUES[int(v) % len(HUES)] if flag else LEFT
                pen.ellipse((sx(a) - r, sy(v) - r, sx(a) + r, sy(v) + r), fill=colour)

    stairs(800, 172, 560, 296, first, "Our winding number along this fibre")
    stairs(800, 556, 560, 210, second, "The same for a fibre of PHerc0139")
    text(1360, 526, "turns along the fibre", MUTED, 17, "rt")
    text(800, 804, "A dot beside its bar disagrees with the person.", MUTED, 17)
    pen.ellipse((800, 835, 808, 843), fill=LEFT)
    text(816, 830, "a patch our own check had already left out", MUTED, 17)
    page.save(RESULTS / "fibres.png")
    for name, d in (("0332", first), ("0139", second)):
        print(
            name,
            "turns",
            round(float(np.ptp(d[1])), 2),
            "kept right",
            round(float(d[4][d[5]].mean()), 3),
            "of",
            int(d[5].sum()),
            "left out right",
            round(float(d[4][~d[5]].mean()), 3),
            "of",
            int((~d[5]).sum()),
        )


if __name__ == "__main__":
    main()
