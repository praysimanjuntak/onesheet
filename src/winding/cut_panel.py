"""One real mesh before and after the cut: its CT surface, the pieces, the sheets underneath.

The mesh was picked for v0.12: the largest ordinary auto-grown one whose pieces fully separate a
confirmed switch. The cut shown is the current recipe's.
"""

import json

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, map_coordinates

from field_panels import DARK, LIGHT, MUTED
from fit_pieces import clean
from piece_panel import samples
from slip import facing
from slip_field import lasagna
from slip_score import load
from switch_panel import AFTER, BEFORE, HIGH, WIDE, section

NAME = "auto_grown_20260421165403705_region_002"
STEP = 8


def surface(points):
    """CT on the mesh, averaged over three voxels along its normal; zero outside."""
    h, w = points.shape[:2]
    at = np.mgrid[0 : h - 1 : 1 / STEP, 0 : w - 1 : 1 / STEP]
    normals = facing(points)
    normals /= np.linalg.norm(normals, axis=2, keepdims=True)
    p, n = (
        np.stack(
            [map_coordinates(a[..., k], at, order=1, cval=np.nan) for k in range(3)], 2
        )
        for a in (points, normals)
    )
    ok = np.isfinite(p).all(2) & np.isfinite(n).all(2)
    image = np.zeros(ok.shape, "f4")
    layers = np.stack([p[ok] + t * n[ok] for t in (-1, 0, 1)])
    image[ok] = samples(layers.reshape(-1, 3)).reshape(3, -1).mean(0)
    low, high = np.percentile(image[ok], [1, 99.5])
    return np.where(ok, np.clip((image - low) / (high - low), 0.04, 1), 0)


def tinted(grey, color):
    """The grey picture in one colour, black where it is empty."""
    rgb = np.array(tuple(int(color[i : i + 2], 16) for i in (1, 3, 5)))
    back = np.array(tuple(int(DARK[i : i + 2], 16) for i in (1, 3, 5)))
    return np.where(grey[..., None] > 0, grey[..., None] * rgb, back).astype("u1")


def beyond(labels, start, other):
    """The first piece met when walking away from the other end of a jump, 0 if none is near."""
    way = np.sign(np.subtract(start, other))
    for k in range(9):
        i, j = np.add(start, k * way)
        if 0 <= i < labels.shape[0] and 0 <= j < labels.shape[1] and labels[i, j]:
            return int(labels[i, j])
    return 0


def main():
    bench, _, _ = load()
    points = bench.geometry[NAME]
    ((_, _, normals, rho),) = lasagna({NAME: points})
    labels = clean(points, normals, rho)
    event = next(
        e
        for e in bench.raw["events"]
        if e["patch"] == NAME and e["status"] == "confirmed"
    )
    steps = sorted(event["transitions"], key=lambda t: t["rc_a"])
    grey = surface(points)
    at = np.mgrid[
        0 : labels.shape[0] - 1 : 1 / STEP, 0 : labels.shape[1] - 1 : 1 / STEP
    ]
    owner = labels[tuple(np.rint(at).astype(int))]
    sides = [
        {beyond(labels, t[one], t[other]) for t in steps} - {0}
        for one, other in (("rc_a", "rc_b"), ("rc_b", "rc_a"))
    ]
    h, w = grey.shape
    gap, wide = 60, WIDE * 1.8
    width = max(2 * w + gap + 90, round(3 * wide) + 80)
    image = Image.new("RGB", (width, h + HIGH * 2 + 190), DARK)
    pen = ImageDraw.Draw(image)
    pen.text((24, 14), "Before: one smooth trace", fill=LIGHT, font_size=30)
    pen.text((w + 60, 14), "After: cut along the jump", fill=LIGHT, font_size=30)
    image.paste(Image.fromarray(tinted(grey, LIGHT)), (24, 62))
    away = [
        distance_transform_edt(~np.isin(labels, list(s))) for s in sides
    ]  # other pieces move with the side they are nearest to
    drawn = [(sides[0], BEFORE, 0), (sides[1], AFTER, gap)]
    for piece in set(np.unique(labels).tolist()) - {0} - sides[0] - sides[1]:
        near = away[1][labels == piece].min() < away[0][labels == piece].min()
        drawn.append(({piece}, MUTED, gap if near else 0))
    for names, color, shift in drawn:
        part = np.where(np.isin(owner, list(names)), grey, 0)
        mask = Image.fromarray(((part > 0) * 255).astype("u1"))
        image.paste(Image.fromarray(tinted(part, color)), (w + 60 + shift, 62), mask)
    y = h + 124
    pen.text((24, y - 44), "The CT under that seam at three places. Each time the trace steps up to the next sheet.", fill=LIGHT, font_size=24)  # fmt: skip
    for k, t in enumerate((steps[2], steps[len(steps) // 2], steps[-3])):
        a, b = tuple(t["rc_a"]), tuple(t["rc_b"])
        picture, line, index, (low, high), _ = section(points, t["axis"], a, b, None)
        dark, bright = np.percentile(picture[picture > 0], [1, 99.5])
        shade = (
            np.clip((picture.astype(float) - dark) / (bright - dark), 0, 1) * 255
        ).astype("u1")
        size = round(wide), round(HIGH * 1.8)
        tile = (
            Image.fromarray(shade).resize(size, Image.Resampling.BICUBIC).convert("RGB")
        )
        draw, line = ImageDraw.Draw(tile), line * 1.8
        for (p, i), (q, j) in zip(zip(line, index), zip(line[1:], index[1:])):
            color = "white" if i >= low and j <= high else BEFORE if j <= low else AFTER
            draw.line([*p, *q], fill=color, width=4)
        image.paste(tile, (24 + k * (size[0] + 16), y))
    pen.text((24, image.height - 40), f"PHercParis4 {NAME}. Switch confirmed by SwitchBench (Colin Mark Robinson). CT and trace: Vesuvius Challenge.", fill=MUTED, font_size=18)  # fmt: skip
    image.save("results/cut.jpg", quality=90, optimize=True)
    print(
        json.dumps(
            {
                "pieces": len(np.unique(labels)) - 1,
                "sides": [sorted(s) for s in sides],
                "vertices": np.bincount(labels.ravel())[1:].tolist(),
                "removed": int(((labels == 0) & np.isfinite(points).all(2)).sum()),
                "transitions": len(steps),
                "separated": sum(
                    labels[tuple(t["rc_a"])] != labels[tuple(t["rc_b"])]
                    or not labels[tuple(t["rc_a"])]
                    for t in steps
                ),
                "size": image.size,
            }
        )
    )


if __name__ == "__main__":
    main()
