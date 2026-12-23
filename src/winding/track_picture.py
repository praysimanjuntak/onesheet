"""The densest group of held-out human arcs in one slice, over the CT, with the sheets of three fits."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARMS = {
    "V": "No tracks",
    "TV": "16-voxel rule",
    "TVK": "Every track kept",
}


def panel(ax, data, z, title):
    x0, x1, y0, y1 = data[f"box_{z}"]
    ct, winding = data[f"ct_{z}"], data[f"q_{z}"]
    ax.imshow(
        ct,
        cmap="gray",
        extent=(x0, x1, y1, y0),
        vmin=np.percentile(ct, 1),
        vmax=np.percentile(ct, 99.7),
    )
    # A sheet is where the winding coordinate is a whole number; sine and cosine hide its step at angle zero.
    y, x = np.mgrid[y0:y1:0.5, x0:x1:0.5]
    turn = 2 * np.pi * winding
    sheets = np.ma.masked_where(np.cos(turn) < 0, np.sin(turn))
    ax.contour(x, y, sheets, levels=[0], colors=["#38a3ff"], linewidths=2.4)
    wrong = right = 0
    for key in data.files:
        if key.startswith("arc_") and round(data[key][0, 2]) == z:
            p, ok = data[key], np.abs(data["off_" + key[4:]]) <= 0.45
            here = (p[:, 0] >= x0) & (p[:, 0] < x1) & (p[:, 1] >= y0) & (p[:, 1] < y1)
            for good, colour in ((ok, "#3ddc5a"), (~ok, "#ff3b3b")):
                q = p[here & good]
                ax.plot(
                    q[:, 0], q[:, 1], "o", ms=10, color=colour, mec="black", mew=0.9
                )
            right, wrong = right + (here & ok).sum(), wrong + (here & ~ok).sum()
    ax.set_title(f"{title}: {wrong} of {right + wrong} off", fontsize=30, pad=14)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_axis_off()
    print(title, "wrong", wrong, "of", right + wrong)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("views", type=Path, help="folder of fit_views.py")
    cli.add_argument("out", type=Path)
    cli.add_argument("--z", type=int, default=10343)
    a = cli.parse_args()
    fig, axes = plt.subplots(1, 3, figsize=(24, 9), dpi=85, layout="constrained")
    for ax, (arm, title) in zip(axes, ARMS.items()):
        panel(ax, np.load(a.views / f"views_sparse_{arm}_s1.npz"), a.z, title)
    fig.savefig(a.out, pil_kwargs={"quality": 84})
