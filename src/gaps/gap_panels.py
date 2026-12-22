"""Display actual training offsets or replay all five frozen transfer windows."""

import argparse
import json

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates

from duet import PACK, SCROLLS
from duet_score import columns
from gap_data import HOME, PLAN, block, load, training
from matched_panels import BLANK, GAIN, INK, LOSS, SUB, TEXT, panel, selected_cells
from pack import write_json
from score import OUT

BG = "#101a24"
TURQUOISE = "#80dfd2"
AMBER = "#ffc467"
TITLES = ("No extra", "Blind offset", "Near blank", "Near ink")


def text(draw, x, y, value, size=17, fill=TEXT):
    draw.text((x, y), value, font_size=size, fill=fill)


def section(ct, anchor, voxel):
    # A true plane through both the floating-point surface anchor and rounded target.
    delta = voxel - anchor
    dist = np.linalg.norm(delta)
    down = delta / dist
    right = np.cross(down, np.eye(3)[np.argmin(abs(down))])
    right /= np.linalg.norm(right)
    row, col = np.mgrid[:180, :300]
    plane = (
        anchor + (row[..., None] - 64) * down / 10 + (col[..., None] - 150) * right / 10
    )
    image = Image.fromarray(
        map_coordinates(ct, plane.transpose(2, 0, 1), order=1)
    ).convert("RGB")
    draw = ImageDraw.Draw(image)
    for y, color in [(64, TURQUOISE), (64 + 10 * dist, AMBER)]:
        draw.ellipse((144, y - 6, 156, y + 6), outline=color, width=2)
    return image


def examples():
    d, specs = load(), list(training().values())
    page = Image.new("RGB", (1196, 1120), BG)
    pen = ImageDraw.Draw(page)
    text(pen, 22, 16, "Where do the negative labels land?", 31)
    text(
        pen,
        22,
        61,
        "One matched triple per training object, chosen by position in the table, not appearance. Native CT, 10 px per voxel.",
        18,
        SUB,
    )
    text(pen, 22, 110, "Training cube", 18, SUB)
    xs = (235, 552, 869)
    for x, title in zip(xs, TITLES[1:], strict=True):
        text(pen, x, 106, title, 22)
    owner = np.repeat(np.arange(len(specs)), np.diff(d["extra_offsets"]))
    examples = []
    for obj in dict.fromkeys(s["scroll"] for s in specs):
        candidates = np.flatnonzero(
            np.array([s["scroll"] == obj for s in specs])[owner]
        )
        i = candidates[len(candidates) // 2]
        spec = specs[owner[i]]
        ct = block(spec)
        origin = np.asarray(spec["index"]) * 128
        y = 149 + len(examples) * 222
        text(pen, 22, y + 6, "PHerc" + obj, 22)
        text(pen, 22, y + 43, spec["site"], 16, SUB)
        text(pen, 22, y + 75, f"step {d['step'][i]:+d} voxels", 17, SUB)
        text(pen, 22, y + 119, f"{len(candidates):,} triples", 17)
        for col, x in enumerate(xs):
            v = d["extra_voxel_zyx"][i, col]
            anchor = d["points_zyx"][d["extra_parent"][i, col]] - origin
            page.paste(section(ct, anchor, v), (x, y))
            text(
                pen,
                x,
                y + 185,
                f"Local ZYX {','.join(map(str, v))}    /    CT {ct[tuple(v)]}",
                16,
                SUB,
            )
        examples.append(
            {
                "site": spec["site"],
                "triple": int(i),
                "position_zyx": d["extra_voxel_zyx"][i].tolist(),
            }
        )
    text(pen, 22, 1043, "Surface anchor", 18, TURQUOISE)
    text(pen, 185, 1043, "Proposed negative", 18, AMBER)
    text(
        pen,
        392,
        1043,
        "Each panel follows its own anchor-to-offset direction. Black outside the source cube.",
        17,
        SUB,
    )
    text(
        pen,
        22,
        1080,
        "Checked targets use a low-density center and six neighbors. Low density alone cannot verify air or absence of ink.",
        18,
    )
    page.save(OUT / "gap-examples.png")
    write_json(OUT / "gap-examples.json", examples)


def compare():
    result = json.loads((OUT / "gap-transfer.json").read_text())
    page = Image.new("RGB", (1470, 1360), BG)
    pen = ImageDraw.Draw(page)
    text(pen, 24, 15, "Do CT-checked negatives help on other scrolls?", 32)
    text(
        pen,
        24,
        65,
        "Same 3D U-Net, three seeds. Predictions at 80% ink-endpoint recall per object. Reference and all four treatments use identical positions.",
        19,
        SUB,
    )
    xs = (236, 441, 646, 851, 1056, 1261)
    for x, title in zip(xs, ("Reference", *TITLES, "Near ink vs none"), strict=True):
        text(pen, x, 115, title, 20, TURQUOISE if title == TITLES[-1] else TEXT)
    records = []
    for obj in SCROLLS:
        table = pq.read_table(PACK / f"{obj}.parquet")
        truth = columns(table, "ink").ravel().astype(bool)
        marked = []
        with np.load(HOME / f"{obj}-logits.npz") as f:
            for arm in PLAN["arms"]:
                cut = result["scrolls"][obj]["all_pairs"][arm]["mean"]["cut"]
                scores = np.mean(
                    [f[f"{arm}-{s}"] for s in PLAN["seeds"]], axis=0, dtype="f8"
                )
                marked.append(scores.ravel() >= cut)
        for sid, origin, ids, rc in selected_cells(table):
            y = 156 + 216 * len(records)
            a, b = marked[0][ids], marked[-1][ids]
            ref = truth[ids]
            fixed, bad = (a != ref) & (b == ref), (a == ref) & (b != ref)
            text(pen, 24, y + 3, "PHerc" + obj, 22)
            text(pen, 24, y + 37, str(sid), 17, SUB)
            text(pen, 24, y + 68, f"row {origin[0]}, col {origin[1]}", 16, SUB)
            text(pen, 24, y + 94, f"{int(ref.sum()):,} / {len(ids):,} ink", 16, SUB)
            text(pen, 24, y + 132, f"{fixed.sum():,} fixed", 18, GAIN)
            text(pen, 24, y + 158, f"{bad.sum():,} new errors", 18, LOSS)
            for x, mask in zip(xs[:-1], [truth, *marked], strict=True):
                page.paste(
                    panel(rc, np.array([BLANK, INK], "u1")[mask[ids].astype("u1")]),
                    (x, y),
                )
            delta = np.full((len(ref), 3), (52, 64, 75), "u1")
            delta[fixed], delta[bad] = GAIN, LOSS
            page.paste(panel(rc, delta), (xs[-1], y))
            records.append(
                {
                    "scroll": obj,
                    "segment": sid,
                    "origin_rc": origin.tolist(),
                    "points": len(ids),
                    "reference_ink": int(ref.sum()),
                    "fixed": int(fixed.sum()),
                    "new_errors": int(bad.sum()),
                }
            )
    if len(records) != 5:
        raise ValueError("expected five published views")
    text(
        pen,
        24,
        1255,
        "Cream = ink     /     black = blank     /     navy = not scored     /     gray = unchanged     /     green = fixed     /     coral = new error",
        19,
    )
    text(
        pen,
        24,
        1297,
        "Same coverage-selected 128 × 128 cells as v0.6, sampled every two pixels. These are sparse classifications, not continuous page readings.",
        18,
        SUB,
    )
    page.save(OUT / "gap-comparison.png")
    write_json(OUT / "gap-cells.json", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("examples", "compare"))
    (examples if p.parse_args().mode == "examples" else compare)()
