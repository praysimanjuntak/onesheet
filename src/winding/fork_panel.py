"""Selected mechanism examples, never a substitute for the 51-line comparison."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from field_panels import DARK, GREEN, LIGHT, MUTED
from forks import PROTOCOL, ROOT
from sources import S3, fetch

BAD = "#ff9972"


def panel():
    with np.load(ROOT / "scores.npz") as f:
        truth, ct = f["truth"], f["ct"]
        ray = np.stack((f["windcon"], f["wsm"]), 1)
    with np.load(ROOT / "forks.npz") as f:
        xyz = f["xyz"].reshape(-1, 3, 3)
    last = np.linalg.norm(xyz[:, 1] - xyz[:, 2], axis=1)
    called = ct.sum(1) == 1
    valid = np.isfinite(ray).all((1, 2)) & (ray[:, :, 0] != ray[:, :, 1]).all(1)
    ok = ct.argmin(1) == truth
    correct = (ray.argmin(2) == truth[:, None]).sum(1)
    canvas = Image.new("RGB", (1260, 670), DARK)
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (26, 16),
        "OneSheet  /  Which endpoint stays on the winding?",
        font_size=33,
        fill=LIGHT,
    )
    draw.text(
        (27, 69),
        "PHerc0332    /    9.596 micron CT    /    Start at the white circle. The hand-traced continuation is green.",
        font_size=21,
        fill=MUTED,
    )
    source = S3 + json.loads(PROTOCOL.read_text())["ct"]
    for j, (title, m) in enumerate(
        [
            ("CT right / both ray proxies wrong", called & ok & (correct == 0)),
            ("CT wrong / both ray proxies right", called & ~ok & (correct == 2)),
            ("CT abstained / neither passed", ct.sum(1) == 2),
        ]
    ):
        ids = np.flatnonzero(valid & m)
        i = ids[np.argsort(last[ids], kind="stable")[len(ids) // 2]]
        loc = np.rint(xyz[i, 0]).astype(int)[::-1] // 128
        key = "/".join(map(str, loc))
        path = fetch(source + key, ROOT / "panel" / key)
        volume = np.memmap(path, "u1", mode="r", shape=(128,) * 3)
        pts = xyz[i] - 128 * loc[::-1]
        x, y, z = np.rint(pts.mean(0)).astype(int)
        x, y = np.clip([x - 32, y - 32], 0, 64)
        image = volume[z - 1 : z + 2, y : y + 64, x : x + 64].mean(0)
        gray = (np.clip((image - 40) / 110, 0, 1) * 255).astype("u1")
        left = 26 + 412 * j
        canvas.paste(
            Image.fromarray(gray).resize((384, 384), Image.Resampling.BILINEAR),
            (left, 119),
        )
        for k, (px, py, _) in enumerate(pts):
            centre = left + 6 * (px - x + 0.5), 119 + 6 * (py - y + 0.5)
            col = "white" if k == 0 else GREEN if k == 1 + truth[i] else BAD
            draw.circle(centre, 10, outline=DARK, width=5)
            draw.circle(centre, 9, outline=col, width=3)
            if k and called[i] and ct[i, k - 1] == 0:
                draw.circle(centre, 5, fill=DARK)
                draw.circle(centre, 3, fill="white")
        draw.text((left, 518), title, font_size=21, fill=LIGHT)
        draw.text(
            (left, 553),
            f"Case {i + 1}   /   {len(ids)} in this group",
            font_size=18,
            fill=MUTED,
        )
    draw.text(
        (26, 605),
        "White dot = CT choice. Orange = a different turn of the same trace. The three images are not a random sample.",
        font_size=19,
        fill=MUTED,
    )
    draw.text(
        (26, 634),
        "Each panel uses the median branch separation in its group with both ray predictions available. Shown: mean of three XY slices.",
        font_size=17,
        fill=MUTED,
    )
    canvas.save(Path("results/forks.png"))


if __name__ == "__main__":
    panel()
