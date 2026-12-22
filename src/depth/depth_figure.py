"""Show the same physical cross-section in both training arms, with held-out results."""

import json

import numpy as np
from PIL import Image, ImageDraw

from depth_data import blocks, load_profiles, sample_path, sites
from pack import write_json
from pairs import profile
from score import OUT
from sources import TRAIN, verified_block

ENTRY = "#65dcff"
DEPTH = "#ffd26e"
TEXT = "#f3f5fa"
MUTED = "#b0c3d2"


def example(obj, delta, train, specs):
    for site, sl, d2 in blocks(train):
        if not site.startswith(obj + "_") or d2 / 2 != delta:
            continue
        with np.load(sample_path(specs[site])) as f:
            xyz, n = f["xyz"], f["normal"]
        eligible = (
            train["matched"][sl]
            & (train["ink"][sl] == 1)
            & (xyz.min(1) > 15)
            & (xyz.max(1) < 112)
        )
        ids = np.flatnonzero(eligible)
        if len(ids):
            j = int(ids[np.argmin(np.linalg.norm(xyz[ids] - 64, axis=1))])
            return site, j, xyz[j], n[j]
    raise ValueError(obj)


def plane(ct, p, n):
    axis = np.cross(n, np.eye(3, dtype="f4")[np.argmin(abs(n))])
    axis /= np.linalg.norm(axis)
    starts = p + axis * np.arange(-176, 177, dtype="f4")[:, None] / 16
    v = profile(ct, starts, np.broadcast_to(n, starts.shape), np.arange(-96, 97) / 16)
    return Image.fromarray(np.rint(v.T).astype("u1")).convert("RGB")


def main():
    train = load_profiles("train")
    specs = {r["site"]: r for r in sites()}
    measures = json.loads((OUT / "depth-score.json").read_text())["placement"][
        "by_object"
    ]
    canvas = Image.new("RGB", (1552, 844), "#101820")
    draw = ImageDraw.Draw(canvas)

    def label(x, y, text, size, color=TEXT):
        draw.text((x, y), text, font_size=size, fill=color)

    label(30, 17, "OneSheet   /   Where does the same training label land?", 36)
    label(
        30,
        70,
        "Native CT through one matched ink target per scroll. Same section twice. Down is the denser side of the oriented normal.",
        22,
        MUTED,
    )
    examples = []
    for i, obj in enumerate(TRAIN):
        x = 30 + 378 * i
        r = measures[obj]
        d = r["delta_voxels"]
        key, j, p, n = example(obj, d, train, specs)
        tile = plane(verified_block(specs[key]), p, n)
        examples.append(
            {
                "scroll": obj,
                "site": key,
                "point_id": j,
                "delta_voxels": d,
                "local_xyz": p.tolist(),
                "normal_xyz": n.tolist(),
            }
        )
        label(x, 126, "PHerc" + obj, 29)
        for y, title, offset, color in [
            (200, "Entry   /   original", 0, ENTRY),
            (456, f"Depth   /   +{d:.1f} voxels", d, DEPTH),
        ]:
            label(x, y - 35, title, 22, color)
            canvas.paste(tile, (x, y))
            cx, cy = x + 176, y + 96 + int(16 * offset)
            for side in (-1, 1):
                draw.line((cx + side * 11, cy, cx + side * 35, cy), fill=color, width=3)
            draw.ellipse((cx - 8, cy - 8, cx + 8, cy + 8), outline=color, width=3)
            draw.line((x + 12, y + 174, x + 92, y + 174), fill="white", width=3)
        label(x, 670, f"Held-out intensity AUC  /  {r['blocks']} sites", 18, MUTED)
        label(x, 698, f"{r['entry_auc']:.4f}", 29, ENTRY)
        label(x + 106, 697, "to", 25, MUTED)
        label(x + 150, 698, f"{r['depth_auc']:.4f}", 29, DEPTH)
    draw.line((30, 753, 1518, 753), fill="#405566")
    label(
        30,
        768,
        "White bar = 5 voxels. Targets are pseudo-labels, not visible ink or measured depth. Intensity AUC rises on 9B but falls on 0500P2.",
        20,
    )
    label(
        30,
        801,
        "Training examples: nearest eligible positive to the center of the first matching cube. AUC uses separate blocks, not these examples.",
        18,
        MUTED,
    )
    canvas.save(OUT / "depth.png")
    write_json(OUT / "depth-examples.json", examples)


if __name__ == "__main__":
    main()
