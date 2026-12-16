"""Illustrate the most conflict-rich matched tile of each training object."""

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from core_data import BASE, PACK, STEP, read_png
from sources import TRAIN


def main():
    with (PACK / "overlap.csv").open() as f:
        rows = list(csv.DictReader(f))
    w = 276
    page = Image.new("RGB", (4 * (w + 8) + 8, 4 * (w + 44) + 110), "#111517")
    draw = ImageDraw.Draw(page)
    draw.text(
        (10, 10),
        "OneSheet  /  Native training targets in overlapping renders",
        font_size=23,
        fill="white",
    )
    draw.text(
        (10, 42),
        "Orange: ink only in A     Cyan: ink only in B     White / black: ink / background     Navy: unknown",
        font_size=16,
        fill="white",
    )
    for k, t in enumerate(
        [
            "A: registered",
            "B: matched into A",
            "Matched disagreements",
            "A: conservative core",
        ]
    ):
        draw.text((9 + k * (w + 8), 76), t, font_size=17, fill="white")
    report = []
    palette = np.array(
        [[16, 43, 62], [0, 0, 0], [245, 245, 245], [255, 122, 45], [47, 201, 249]], "u1"
    )
    for i, obj in enumerate(TRAIN):
        row = max(
            (r for r in rows if r["object"] == obj), key=lambda r: int(r["discordant"])
        )
        left, right = row["a"], row["b"]
        with np.load(PACK / f"{left}-{right}.npz") as f:
            uv, a, b = f["a"], f["class_a"], f["class_b"]
        corners, weights = np.unique(uv[a != b] // 512, axis=0, return_counts=True)
        original = read_png(BASE / f"{left}.png")
        origin = np.minimum(
            corners[weights.argmax()] * 512, np.asarray(original.shape) - 512
        )
        top, col = map(int, origin)
        use = ((uv >= origin) & (uv < origin + 512)).all(1)
        rc = tuple(((uv[use] - origin) // STEP).T)
        a, b = a[use], b[use]
        projected = np.zeros((512 // STEP, 512 // STEP), "u1")
        overlay = np.zeros_like(projected)
        projected[rc] = b
        overlay[rc] = np.where(a == b, a, np.where(a == 2, 3, 4))
        chip = np.s_[top : top + 512, col : col + 512]
        core = read_png(PACK / f"{left}.png")[chip]
        y = 104 + i * (w + 44)
        n = int((a != b).sum())
        draw.text(
            (9, y),
            f"PHerc{obj}    A {left}    B {right}    row {top}, col {col}     {n:,} conflicts / {len(a):,} matches",
            font_size=17,
            fill="white",
        )
        for j, m in enumerate((original[chip], projected, overlay, core)):
            image = Image.fromarray(palette[m]).resize((w, w), Image.Resampling.NEAREST)
            page.paste(image, (8 + j * (w + 8), y + 28))
        report.append(
            {
                "object": obj,
                "a": left,
                "b": right,
                "crop_rc": [top, col],
                "matched": len(a),
                "conflicts": n,
            }
        )
        del original, core
    page.save("results/core-gallery.png")
    Path("results/core-gallery.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
