"""Consistent crops on all public reference views, chosen before looking at scores."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from duet import HOME, TEST
from pack import write_json
from sources import ROOT


def densest(ink):
    # Same deterministic 64-pixel grid for every treatment of a given view.
    h, w = np.array(ink.shape) // 64
    bins = ink[: 64 * h, : 64 * w].reshape(h, 64, w, 64).sum((1, 3))
    mass = np.lib.stride_tricks.sliding_window_view(bins, (4, 8)).sum((-1, -2))
    r, c = np.unravel_index(mass.argmax(), mass.shape)
    return int(64 * r), int(64 * c)


def target(labels, weight=None):
    image = np.array([[15, 43, 61], [10, 12, 13], [248, 246, 229]], "u1")[labels]
    if weight is not None:
        alpha = weight.astype("f4")[:, :, None] / 4
        image = np.rint((image.astype("f4") - 128) * alpha + 128).astype("u1")
        image[weight == 0] = [15, 43, 61]
    return Image.fromarray(image)


def sheet(name, title, caption, headers, panels):
    canvas = Image.new("RGB", (1270, 116 + len(panels) * 191), "#10191e")
    pen = ImageDraw.Draw(canvas)
    pen.text((15, 8), title, font_size=26, fill="#f1ecdf")
    pen.text((15, 44), caption, font_size=16, fill="#bdcbd0")
    for j, header in enumerate(headers):
        pen.text((15 + j * 312, 77), header, font_size=19, fill="#8dd9d0")
    records = []
    for i, (record, images) in enumerate(panels):
        y = 111 + 191 * i
        pen.text(
            (15, y),
            f"{record['segment']}     /     row {record['row']}, col {record['col']}",
            font_size=16,
            fill="#f1ecdf",
        )
        for j, image in enumerate(images):
            canvas.paste(image.resize((306, 153)), (15 + j * 312, y + 24))
        records.append(record)
    canvas.save(f"results/{name}.png")
    write_json(Path(f"results/{name}.json"), records)


def label_panel(name, truth, valid, proposal, q):
    y, x = densest(truth & valid)
    region = np.s_[y : y + 256, x : x + 512]
    ok = valid[region]
    ref = np.where(ok, truth[region].astype("u1") + 1, 0)
    a = np.where(ok, proposal[region], 0)
    w = np.where(ok, q[region], 0)
    return {"segment": name, "row": y, "col": x}, [
        target(ref),
        target(a),
        target(np.where(w == 4, a, 0)),
        target(a, w),
    ]


def training_sheet(panels):
    sheet(
        "soft-labels",
        "OneSheet  /  Training targets on six objects",
        "White = ink, black = blank, navy = no target. In Soft, gray means less weight. Highest reference ink mass per view. No cross-render veto here.",
        ["Reference", "Native", "Core interior", "Soft confidence"],
        panels,
    )


def main():
    panels = []
    for root in (TEST, ROOT / "consensus/fresh"):
        for c in json.loads((root / "cases.json").read_text()):
            sid = c["sid"]
            if c["scroll"] == "0343P":
                continue
            ref = np.load(root / f"{sid}-labels.npy", mmap_mode="r")
            y, x = densest(ref == 2)
            region = np.s_[y : y + 256, x : x + 512]
            row = {
                "segment": f"PHerc{c['scroll']}  /  {sid}",
                "row": y + c["origin"][0],
                "col": x + c["origin"][1],
            }
            panels.append((row, [target(ref[region])]))
            for name in (
                "maps/" + sid + "-base",
                "maps/" + sid + "-soft-42",
                "argus/maps/" + sid + "-base",
            ):
                image = np.load(HOME / (name + ".npy"), mmap_mode="r")[region]
                panels[-1][1].append(Image.fromarray(np.rint(image / 257).astype("u1")))
    sheet(
        "duet-transfer",
        "OneSheet  /  Surface-reader transfer on four scrolls",
        "Same native crop. White = reference ink or high score. Navy = unlabeled. Fixed 0 to 1 scale. All eight views; 256 x 512 highest reference ink mass on a 64 px grid.",
        ["Reference", "Stock Reader V3", "V3 + Soft, seed 42", "Argus V3"],
        panels,
    )


if __name__ == "__main__":
    main()
