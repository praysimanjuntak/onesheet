"""Picture for the front page: wrong pairs of the unchecked traces by health, in the two fit windows that judge them."""

import json
from pathlib import Path

from PIL import Image, ImageDraw

RESULTS = Path("results")
WINDOWS = {
    "fit-judge-w2.json": ("z 13400 to 14400, where I found it", "#6ea6d8"),
    "fit-judge-w3.json": ("z 8000 to 9000, the test", "#86d9c9"),
}


def main():
    dark, light, muted = "#101a1f", "#f5efe0", "#9fb0b5"
    page = Image.new("RGB", (1400, 640), dark)
    pen = ImageDraw.Draw(page)

    def text(x, y, value, colour=light, size=20, anchor="lt"):
        pen.text((x, y), value, font_size=size, fill=colour, anchor=anchor)

    text(
        36, 30, "The more of a trace OneSheet keeps, the less it mixes sheets", size=34
    )
    text(
        36,
        80,
        "Percent of random point pairs of one unchecked trace that lie on different sheets, by a spiral fit that never saw it.",
        muted,
    )
    x, base, tall = 36, 548, 350
    pen.line((36, base, 1364, base), fill="#43585f", width=2)
    for j, (file, (title, colour)) in enumerate(WINDOWS.items()):
        pen.rectangle((x, 124, x + 20, 144), fill=colour)
        text(x + 30, 125, title)
        x += 380
        steps = json.loads((RESULTS / file).read_text())["health"][
            "wrong_pairs_by_tenth"
        ]
        for i, v in enumerate(steps):
            a = 44 + i * 132 + j * 60
            top = base - round(v / 0.42 * tall)
            pen.rectangle((a, top, a + 54, base - 2), fill=colour)
            text(a + 27, top - 8, f"{100 * v:.0f}", light, 18, "mb")
    for i in range(10):
        good = i >= 8
        name = "0.9 to 1" if i == 9 else f"0.{i} to 0.{i + 1}"
        text(44 + i * 132 + 57, base + 14, name, "#86d9c9" if good else light, 20, "mt")
    text(44 + 8.5 * 132 + 57, base + 48, "healthy", "#86d9c9", 22, "mt")
    text(36, base + 48, "Health: the share of the trace the cutter keeps", muted)
    page.save(RESULTS / "health.png")


if __name__ == "__main__":
    main()
