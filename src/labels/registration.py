"""Check the ink-coordinate mapping on four complete fine teacher files.

This measures agreement with source predictions, never independent accuracy.
Only training sites are used. Decoder memory is bounded by a temporary mmap.
"""

import json
import tempfile
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates

from blocks import classes, shift
from sources import ROOT, SRC, TRAIN, digest, fetch


def agreement(a, b):
    return {
        "support": len(a),
        "ink": int(a.sum()),
        "iou": float((a & b).sum() / (a | b).sum()),
        "disagreement": float(np.mean(a != b)),
    }


def subset(sites, obj):
    # Pick the best-covered segment (total available training points), not
    # the best result. Inspect it against the continuous, pre-resize teacher.
    parts = {}
    for r in sites:
        if r["scroll"] != obj or r["split"] != "train":
            continue
        with np.load(ROOT / "points" / (r["site"] + ".npz")) as f:
            seg, rc, label = f["segment"], f["rc"], f["y"]
        for i, sid in enumerate(r["segments"]):
            take = seg == i
            if take.any():
                parts.setdefault(sid, []).append((rc[take], label[take]))
    sid = max(parts, key=lambda s: sum(len(p) for p, _ in parts[s]))
    uv, y = (np.concatenate(col) for col in zip(*parts[sid], strict=True))
    return sid, uv, y.astype(bool)


def compare(teacher, info, sid, rc, labels):
    if list(teacher.shape) != info["fine_hw"] or teacher.dtype != np.uint8:
        raise ValueError((sid, teacher.shape, teacher.dtype))
    ratio = np.array(info["fine_hw"]) / info["native_hw"]

    def truth(uv):
        return map_coordinates(teacher, ((uv + 10.5) * ratio - 10.5).T, order=1)

    mask = classes(sid)
    # Reader v2 indexed without correcting the exporter's half cell.
    plain = mask[tuple(np.floor(rc + 0.5).astype(int).T)]
    valid = (plain == 1) | (plain == 3)
    original = truth(rc[valid]) >= 128
    stats = {
        "plain": agreement(original, plain[valid] == 3),
        "remapped": agreement(original, labels[valid]),
        "shift": shift(info).tolist(),
    }
    # Independent of prediction quality: choose a label-rich patch of the
    # training samples and overlay masks, highlighting mismatches at edges.
    idx, count = np.unique(rc[labels].astype(int) // 256, axis=0, return_counts=True)
    origin = idx[np.argmax(count)] * 256
    origin = np.minimum(origin, np.array(mask.shape) - 270)
    grid = np.indices((256, 256)).reshape(2, -1).T + origin
    fine = truth(grid) >= 128
    images = []
    for delta in (np.zeros(2), shift(info)):
        state = mask[tuple(np.rint(grid + delta).astype(int).T)]
        clean = (state == 1) | (state == 3)
        im = np.zeros((len(grid), 3), dtype="u1")
        im[~clean] = (25, 39, 55)
        im[fine & clean] = (255, 115, 55)
        im[(state == 3) & ~fine] = (48, 170, 255)
        im[(state == 3) & fine] = (225, 225, 225)
        images.append(Image.fromarray(im.reshape(256, 256, 3)))
    stats["origin_rc"] = origin.tolist()
    return stats, images


def main():
    geo = json.loads((SRC / "geometry.json").read_text())
    sites = json.loads((ROOT / "points/sites.json").read_text())
    page = Image.new("RGB", (4 * 264, 2 * 292), "#171a1d")
    pen = ImageDraw.Draw(page)
    report = {}
    for j, obj in enumerate(TRAIN):
        sid, uv, y = subset(sites, obj)
        info = geo[sid]
        path = fetch(info["teacher"], SRC / sid / "teacher.tif")
        with tempfile.TemporaryDirectory(dir=ROOT) as d:
            im = tifffile.imread(path, out=Path(d) / "teacher.raw", maxworkers=2)
            stats, images = compare(im, info, sid, uv, y)
            del im
        report[obj] = dict(
            segment=sid, teacher=info["teacher"], sha256=digest(path), **stats
        )
        for k, image in enumerate(images):
            page.paste(image, (264 * j, 292 * k + 29))
            title = "area resize" if k == 0 else "half-cell correction"
            pen.text((264 * j + 3, 292 * k + 5), f"PHerc{obj} / {title}", fill="white")
        print(obj, sid, stats, flush=True)
    out = ROOT / "review"
    out.mkdir(exist_ok=True)
    page.save(out / "registration.png")
    (out / "registration.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
