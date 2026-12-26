"""Picture for the front page: wrong pairs of the unchecked traces after one check and after two, from traces-count-public.json."""

import json
from pathlib import Path

from PIL import Image, ImageDraw

RESULTS = Path("results")
WINDOWS = {
    "public tracks only, z 13400 to 14400": ("#6ea6d8", 0),
    "public tracks only, z 8000 to 9000": ("#86d9c9", 106),
}
GROUPS = {
    "all": ("All unchecked", "traces"),
    "pass the count": ("The count", "passes them"),
    "healthy": ("The cutter keeps", "80% or more"),
    "healthy and pass the count": ("Both", ""),
}


def main():
    dark, light, muted = "#101a1f", "#f5efe0", "#9fb0b5"
    page = Image.new("RGB", (1400, 640), dark)
    pen = ImageDraw.Draw(page)

    def text(x, y, value, colour=light, size=20, anchor="lt"):
        pen.text((x, y), value, font_size=size, fill=colour, anchor=anchor)

    text(36, 30, "Two checks leave the fewest traces that mix sheets", size=34)
    text(
        36,
        80,
        "Percent of random point pairs of one unchecked trace that lie on different sheets, by a spiral fit that never saw it.",
        muted,
    )
    result = json.loads((RESULTS / "traces-count-public.json").read_text())
    base, tall, x = 536, 340, 36
    pen.line((36, base, 1364, base), fill="#43585f", width=2)
    for name, (colour, shift) in WINDOWS.items():
        pen.rectangle((x, 124, x + 20, 144), fill=colour)
        text(x + 30, 125, name.split(", ")[1])
        x += 230
        for i, group in enumerate(GROUPS):
            share = result[name][group]["wrong pairs"][0]
            a = 96 + i * 332 + shift
            top = base - round(share / 0.2 * tall)
            pen.rectangle((a, top, a + 100, base - 2), fill=colour)
            text(a + 50, top - 8, f"{100 * share:.1f}", light, 22, "mb")
    for i, lines in enumerate(GROUPS.values()):
        for j, line in enumerate(lines):
            colour = "#86d9c9" if lines[0] == "Both" else light
            text(96 + i * 332 + 103, base + 14 + j * 28, line, colour, 22, "mt")
    page.save(RESULTS / "traces-count.png")


if __name__ == "__main__":
    main()
