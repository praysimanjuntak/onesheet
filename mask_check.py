"""Check the integer shift on actual Reader v2 IR-control labels and comparable rolled masks."""

import csv
import json
import tempfile
from pathlib import Path

import numpy as np
import tifffile
import zarr
from PIL import Image, ImageDraw

from blocks import classes, shift
from sources import ROOT, SRC, extract_masks


def area_at(image, rc, shape):
    """The floor/ceil pooling windows in Reader v2's torch area resize."""
    out = np.empty(rc.shape[1], dtype="f4")
    dim = np.asarray(image.shape)[:, None]
    size = np.asarray(shape)[:, None]
    for k in range(0, len(out), 100000):
        p = rc[:, k : k + 100000]
        lo = p * dim // size
        hi = ((p + 1) * dim + size - 1) // size
        lengths = hi - lo
        total = np.zeros(p.shape[1], dtype="i4")
        for i, j in np.ndindex(*lengths.max(1)):
            use = (i < lengths[0]) & (j < lengths[1])
            total[use] += image[lo[0, use] + i, lo[1, use] + j]
        out[k : k + len(total)] = total / lengths.prod(0)
    return out


def compare(record):
    seg = record["segment"]
    base = SRC / "references" / seg
    is_ir = seg.endswith("tifxyz")
    if is_ir:

        def load(k):
            with Image.open(base / f"truth_{k}.png") as im:
                return np.asarray(im) > 0

        y = load("ink")
        valid = y | load("noink")
    else:
        y = zarr.open_array(base / "inklabels.zarr/0", mode="r")[:] > 0
        valid = zarr.open_array(base / "supervision.zarr/0", mode="r")[:] > 0
    shape = y.shape
    with tifffile.TiffFile(base / "teacher.tif") as t:
        fine = t.pages[0].shape
    delta = np.rint(shift({"native_hw": shape, "fine_hw": fine})).astype(int)[:, None]
    rc = np.array(np.nonzero(valid))
    rc = rc[:, ((rc + delta) < np.array(shape)[:, None]).all(0)]
    target = y[tuple(rc)]
    if is_ir:
        # Read the released training target, not an approximation of it.
        sid = seg[:14]
        with (SRC / "manifest.csv").open() as f:
            row = next(r for r in csv.DictReader(f) if r["segment"] == seg)
        extract_masks({sid: row})
        mask = classes(sid)
        labels = [mask[tuple(p)] for p in (rc, rc + delta)]
    else:
        # These segments were absent from the 46 training canvases. Recreate
        # the teacher thresholds only within the official native supervision.
        with tempfile.TemporaryDirectory(dir=ROOT) as d:
            teacher = tifffile.imread(
                base / "teacher.tif", out=Path(d) / "teacher.raw", maxworkers=2
            )
            labels = []
            for p in (rc, rc + delta):
                value = area_at(teacher, p, shape)
                labels.append(np.where(value >= 128, 3, np.where(value <= 64, 1, 0)))
            del teacher
    common = ((labels[0] & labels[1]) & 1) != 0
    ref = target[common]
    metrics = {
        "segment": seg,
        "raw": int(valid.sum()),
        "common": int(common.sum()),
        "ink": int(ref.sum()),
        "offset": delta.ravel().tolist(),
    }
    images = []
    crop = np.asarray(record["crop_rc"])[:, None]
    coords = rc[:, common] - crop
    inside = ((coords >= 0) & (coords < 512)).all(0)
    for name, label in zip(("plain", "registered"), labels, strict=True):
        pred = label[common] == 3
        tp = int((pred & ref).sum())
        fp = int((pred & ~ref).sum())
        fn = int((~pred & ref).sum())
        metrics[name] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "iou": tp / (tp + fp + fn),
            "recall": tp / (tp + fn),
            "precision": tp / (tp + fp),
        }
        canvas = np.empty((512, 512, 3), "u1")
        canvas[:] = (22, 37, 52)
        palette = np.array(
            [[0, 0, 0], [245, 126, 54], [55, 163, 255], [230, 230, 230]], "u1"
        )
        indices = 2 * pred[inside].astype("u1") + ref[inside]
        canvas[tuple(coords[:, inside])] = palette[indices]
        images.append(Image.fromarray(canvas).resize((306, 306)))
    return metrics, images


def main():
    report = []
    page = Image.new("RGB", (4 * 315, 3 * 345), "#14191d")
    draw = ImageDraw.Draw(page)
    for i, record in enumerate(json.loads(Path("results/references.json").read_text())):
        metrics, imgs = compare(record)
        report.append(metrics)
        label = "0343P IR" if i == 5 else "0139 " + record["segment"][15:19]
        for j, im in enumerate(imgs):
            x, y = (i % 2 * 2 + j) * 315, i // 2 * 345
            draw.text(
                (x + 4, y + 8),
                label + (" / area resize" if not j else " / registered"),
                fill="white",
            )
            page.paste(im, (x, y + 29))
        print(label, metrics, flush=True)
    page.save("results/mask_check.png")
    Path("results/mask_check.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
