"""Two pictures of the Reader V5 test: the error rates of four readers, and one spot per scroll.

Each spot is centred on the Bench Mini crop published before Reader V5 existed.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bench import pixels
from reader_v5 import HOME, RESULTS

SPOTS = {
    "20260220213127": "PHerc0841",
    "w058": "PHerc1447",
    "w074_retraced": "PHerc0306B",
    "z11_hand_strokes_v1": "PHerc0846B",
}
SIZE, SHOW, GAP, TOP, LEFT = 512, 360, 10, 66, 40
INK, FALSE, BLANK, UNKNOWN = (
    (20, 20, 20),
    (214, 60, 40),
    (238, 236, 230),
    (206, 204, 198),
)


def cut80(label, scores):
    """The highest threshold that still finds 80% of the labelled ink."""
    ink = np.sort(scores[label == 2])[::-1]
    return ink[int(np.ceil(0.8 * len(ink))) - 1]


def paint(label, called):
    out = np.where((label > 0)[..., None], BLANK, UNKNOWN).astype("u1")
    out[called] = INK
    out[called & (label == 1)] = FALSE
    return out


def chart():
    """Blank papyrus called ink by every reader, at the same recall."""
    done = json.loads((RESULTS / "reader-v5.json").read_text())
    dark, light, muted = "#101a1f", "#f5efe0", "#9fb0b5"
    colours = {
        "Reader V3": "#8a999e",
        "Rectina M6": "#6ea6d8",
        "Argus V3": "#dfae5c",
        "Reader V5": "#86d9c9",
    }
    groups = {"Average": done["equal_object"]} | {
        "PHerc" + k: v for k, v in done["per_object"].items()
    }
    page = Image.new("RGB", (1400, 640), dark)
    pen = ImageDraw.Draw(page)

    def text(x, y, value, colour=light, size=20, anchor="lt"):
        pen.text((x, y), value, font_size=size, fill=colour, anchor=anchor)

    text(36, 30, "How much blank papyrus does each reader call ink?", size=34)
    text(
        36,
        80,
        "Percent of labelled blank papyrus, each reader set to find 80% of the labelled ink. Lower is better.",
        muted,
    )
    x = 36
    for name, colour in colours.items():
        pen.rectangle((x, 124, x + 20, 144), fill=colour)
        text(x + 30, 125, name)
        x += 180
    base, tall = 566, 360
    pen.line((36, base, 1364, base), fill="#43585f", width=2)
    for i, (title, group) in enumerate(groups.items()):
        left = 44 + i * 270
        for j, (name, colour) in enumerate(colours.items()):
            v = group[name]["fpr"]
            a = left + j * 58
            top = base - round(v / 0.4 * tall)
            pen.rectangle((a, top, a + 46, base - 2), fill=colour)
            text(a + 23, top - 8, f"{100 * v:.1f}", light, 18, "mb")
        text(left + 110, base + 16, title, light if i else "#86d9c9", 22, "mt")
    page.save(RESULTS / "readers.png")


def spots():
    mini = {
        r["sid"]: r["offset_yx"]
        for r in json.loads((RESULTS / "bench-mini.json").read_text())
    }
    names = ("CT", "Labels", "Reader V3", "Reader V5")
    font = ImageFont.load_default(size=19)
    small = ImageFont.load_default(size=15)
    page = Image.new(
        "RGB",
        (LEFT + 4 * SHOW + 3 * GAP, TOP + 4 * SHOW + 3 * GAP),
        "white",
    )
    pen = ImageDraw.Draw(page)
    for j, name in enumerate(names):
        pen.text((LEFT + j * (SHOW + GAP), 8), name, "black", font)
    for j, note in (
        (1, "Black: ink. Light: blank. Grey: no label."),
        (2, "Both find 80% of the ink. Red: labelled blank papyrus called ink."),
    ):
        pen.text((LEFT + j * (SHOW + GAP), 36), note, "black", small)
    for i, (sid, title) in enumerate(SPOTS.items()):
        label = np.load(Path("data/bench/labels") / (sid + ".npy"))
        ct = np.load(HOME / "ct" / (sid + ".npy"), mmap_mode="r")
        keep = label != 0
        v3 = np.load(Path("data/bench/stock") / (sid + ".npy"))
        v5 = np.zeros(label.shape, "u2")
        v5[keep] = pixels(np.load(HOME / "forward" / (sid + ".npy")), keep)
        y, x = (
            int(np.clip(m + 128 - SIZE // 2, 0, n - SIZE))
            for m, n in zip(mini[sid], label.shape, strict=True)
        )
        box = np.s_[y : y + SIZE, x : x + SIZE]
        plane = ct[10][box].astype("f4")
        lo, hi = np.percentile(plane, (1, 99))
        grey = (np.clip((plane - lo) / max(hi - lo, 1), 0, 1) * 255).astype("u1")
        shown = [
            np.repeat(grey[..., None], 3, 2),
            paint(np.where(label == 2, 0, label), label == 2)[box],
        ]
        for score in (v3, v5):
            shown.append(paint(label, keep & (score >= cut80(label, score)))[box])
        for j, tile in enumerate(shown):
            page.paste(
                Image.fromarray(tile).resize((SHOW, SHOW), Image.LANCZOS),
                (LEFT + j * (SHOW + GAP), TOP + i * (SHOW + GAP)),
            )
        tag = Image.new("RGB", (SHOW, LEFT), "white")
        ImageDraw.Draw(tag).text((SHOW // 2, 18), title, "black", font, anchor="mm")
        page.paste(tag.rotate(90, expand=True), (0, TOP + i * (SHOW + GAP)))
    page.save(RESULTS / "reader-v5.jpg", quality=90)


if __name__ == "__main__":
    chart()
    spots()
