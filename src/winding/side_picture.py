"""The same place in several spiral fits, one row each, from the views of fit_views.py --through.

Left the slice with the sheets of the fit and the points people marked, right the scan on one sheet of the fit and,
below it, the same sheet cut in that slice.

uv run side_picture.py 10343 out.jpg "Fit from hand-checked patches=checked.npz" "Fit from ours=ours.npz"
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

MM = 0.0096  # millimetres a voxel
YELLOW, BLUE, GREEN, RED, FRAME = "#ffd23f", "#38a3ff", "#3ddc5a", "#ff4a4a", "#5ad1ff"
BOLD = {"color": "white", "weight": "bold"}


def slice_panel(ax, data, z, name):
    x0, x1, y0, y1 = data[f"box_{z}"]
    ct = data[f"ct_{z}"]
    low, high = np.percentile(ct, (1, 99.7))
    ax.imshow(ct, cmap="gray", extent=(x0, x1, y1, y0), vmin=low, vmax=high)
    # A sheet is where the winding coordinate differs from the shown one by a whole number.
    y, x = np.mgrid[y0:y1:0.5, x0:x1:0.5]
    turn = 2 * np.pi * (data[f"q_{z}"] - float(data["part"]))
    sheets = np.ma.masked_where(np.cos(turn) < 0, np.sin(turn))
    ax.contour(x, y, sheets, levels=[0], colors=[BLUE], linewidths=2)
    right = wrong = 0
    for key in data.files:
        if key.startswith("arc_") and round(data[key][0, 2]) == z:
            p, good = data[key], np.abs(data["off_" + key[4:]]) <= 0.45
            here = ((p[:, :2] >= (x0, y0)) & (p[:, :2] < (x1, y1))).all(1)
            q, w = p[here & good], p[here & ~good]
            ax.plot(q[:, 0], q[:, 1], "o", ms=7, color=GREEN, mec="black", mew=0.7)
            ax.plot(w[:, 0], w[:, 1], "x", ms=11, color="black", mew=6)
            ax.plot(w[:, 0], w[:, 1], "x", ms=10, color=RED, mew=3.2)
            right, wrong = right + len(q), wrong + len(w)
    line = data[f"line_{z}"]
    ax.plot(line[:, 2], line[:, 1], color=YELLOW, lw=2.6)
    text = f"{name}\n{wrong} of {right + wrong} points on the wrong sheet"
    box = {"fc": "black", "ec": "none", "alpha": 0.78, "pad": 5}
    ax.text(0.02, 0.985, text, transform=ax.transAxes, va="top", fontsize=16.5, bbox=box, **BOLD)
    ax.plot([x0 + 14, x0 + 14 + 1 / MM], [y1 - 16] * 2, color="white", lw=5)
    ax.text(x0 + 14, y1 - 24, f"1 mm    slice z {z}", fontsize=15, va="bottom", bbox=box | {"pad": 2}, **BOLD)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    print(f"{name}: {wrong} of {right + wrong} on the wrong sheet")
    return low, high


def surface_panels(above, below, data, z, frame, grey, scale):
    surface, row, cut = data[f"surface_{z}"], int(data[f"row_{z}"]), data[f"cut_{z}"]
    height, width = surface.shape
    low, high = np.percentile(surface[surface > 0], (1, 99.5))
    above.imshow(surface, cmap="gray", vmin=low, vmax=high, aspect="auto")
    for ends in ([0, 45], [width - 45, width]):
        above.plot(ends, [row, row], color=YELLOW, lw=4)
    if scale:
        above.plot([60, 60 + 5 / MM], [height - 40] * 2, color="white", lw=5)
        above.text(60, height - 65, "5 mm", fontsize=17, va="bottom", **BOLD)
    middle = len(cut) // 2
    cut = cut[middle - 120 : middle + 121]
    below.imshow(cut, cmap="gray", vmin=grey[0], vmax=grey[1], aspect="auto", extent=(0, width, 60, -60))
    below.axhline(0, color=YELLOW, lw=1.6)
    above.set_xlim(0, width)
    above.set_ylim(height, 0)
    if frame:
        for ax, top, bottom in ((above, 8, height - 8), (below, -58, 58)):
            corner, size = (frame[0], top), (frame[1] - frame[0], bottom - top)
            ax.add_patch(plt.Rectangle(corner, *size, fill=False, ec=FRAME, lw=3.2))


def main(z, out, fits, frame, note):
    head = 0.62 if note else 0.2
    tall = 5.35 * len(fits) + head
    fig = plt.figure(figsize=(20, tall), dpi=100)
    grid = GridSpec(
        2 * len(fits), 2, fig, width_ratios=(1, 2.62), height_ratios=(3.1, 1) * len(fits),
        left=0.004, right=0.996, top=1 - head / tall, bottom=0.004, wspace=0.012, hspace=0.05,
    )  # fmt: skip
    for i, fit in enumerate(fits):
        name, file = fit.split("=", 1)
        data = np.load(file)
        left = fig.add_subplot(grid[2 * i : 2 * i + 2, 0])
        above, below = (fig.add_subplot(grid[2 * i + k, 1]) for k in (0, 1))
        grey = slice_panel(left, data, z, name)
        surface_panels(above, below, data, z, frame, grey, scale=i == 0)
        for ax in (left, above, below):
            ax.set_axis_off()
    if note:
        for x, text, colour in ((0.004, "Cut across the scroll", "#333333"), (0.29, note, "#0b6b94")):
            fig.text(x, 1 - 0.1 / tall, text, va="top", fontsize=18, weight="bold", color=colour)
    fig.savefig(out, **({"pil_kwargs": {"quality": 84}} if out.endswith("jpg") else {}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    cli.add_argument("z", type=int)
    cli.add_argument("out")
    cli.add_argument("fits", nargs="+", metavar="NAME=views.npz")
    cli.add_argument("--frame", type=int, nargs=2, metavar=("FROM", "TO"), help="frame these columns of the surface")
    cli.add_argument("--note", default="", help="one line above the right side")
    main(**vars(cli.parse_args()))
