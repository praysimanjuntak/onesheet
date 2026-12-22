"""Independent reference check of label registration, not of physical depth.

Use the complete published native supervision on five PHerc0139 segments and
Russo's independently registered infrared positives and negatives on PHerc0343P.
Compare the same fine teacher in both arms, not predictions from our reader.
"""

import csv
import json
import tempfile
from pathlib import Path

import numpy as np
import tifffile
import zarr
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates

from controls import IR
from score import binary
from sources import ROOT, S3, SRC, digest, fetch

SEGMENTS = (
    "20260317000000-w035_2026031718",
    "20260302000000-w039_2026030210",
    "20250831000000-w040_2025083102",
    "20260108000000-w041_2026010816",
    "20260115000000-w044_2026011522",
    "20250511003658-tifxyz",
)


def references(segment):
    folder = SRC / "references" / segment
    if segment.endswith("tifxyz"):

        def mask(name):
            with Image.open(fetch(IR + name, folder / name)) as im:
                return np.asarray(im) > 0

        ink = mask("truth_ink.png")
        supervision = ink | mask("truth_noink.png")
        base = IR
        with (SRC / "manifest.csv").open() as f:
            source = S3 + next(
                r["teacher_map_s3"]
                for r in csv.DictReader(f)
                if r["segment"].startswith(segment[:14])
            )
    else:
        prefix = S3 + "PHerc0139/segments/" + segment + "/"
        base = prefix + "ink-labels/9.362um-volume-20250728140407/20260918/"

        def mask(name):
            d = f"{name}.zarr/0/"
            for suffix in ["zarr.json", "c/0/0"]:
                fetch(base + d + suffix, folder / d / suffix)
            return zarr.open_array(folder / d, mode="r")[:] > 0

        ink = mask("inklabels")
        supervision = mask("supervision")
        source = (
            prefix
            + "ink-detection/PHerc0139-"
            + segment[:14]
            + "-2.399um-0.22m-78keV-volume-20260102150214-20260417190342-new_canon_autoresearch_recipe-tile256-stride128.tif"
        )
    path = fetch(source, folder / "teacher.tif")
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        teacher = tifffile.imread(path, out=Path(tmp) / "teacher.raw", maxworkers=2)
        rc = np.array(np.nonzero(supervision))
        y = ink[supervision]
        ratio = (np.array(teacher.shape) / ink.shape)[:, None]
        # Only count in-bounds points common to both projections.
        grid = [(rc + c) * ratio - c for c in (0.5, 10.5)]
        valid = np.logical_and.reduce(
            [
                ((g >= 0) & (g <= np.array(teacher.shape)[:, None] - 1)).all(0)
                for g in grid
            ]
        )
        y, rc = y[valid], rc[:, valid]
        scores = [map_coordinates(teacher, g[:, valid], order=1) for g in grid]
        del teacher
    stats = {
        "segment": segment,
        "labels": base,
        "source": source,
        "sha256": digest(path),
        "supervised": int(supervision.sum()),
        "common": len(y),
        "ink": int(y.sum()),
    }
    for name, p in zip(["plain", "registered"], scores, strict=True):
        pos = p >= 128
        tn = int((~y & ~pos).sum())
        tp = int((y & pos).sum())
        stats[name] = dict(
            binary(y, p),
            recall=tp / int(y.sum()),
            specificity=tn / int((~y).sum()),
            iou=tp / int((y | pos).sum()),
        )
    # Before/after on a fixed reference-selected crop, no model-based choice.
    key, n = np.unique(rc[:, y].T // 512, axis=0, return_counts=True)
    top = key[n.argmax()] * 512
    stats["crop_rc"] = top.tolist()
    pixel = rc.T - top
    inside = ((pixel >= 0) & (pixel < 512)).all(1)
    images = []
    for values in (y * 255, *scores):
        buf = np.zeros((512, 512, 3), "u1")
        buf[:] = (19, 38, 52)
        buf[tuple(pixel[inside].T)] = values[inside, None]
        images.append(Image.fromarray(buf).resize((288, 288)))
    return stats, images


def main():
    rows = []
    page = Image.new("RGB", (3 * 296, 6 * 316), "#151a1d")
    draw = ImageDraw.Draw(page)
    for i, segment in enumerate(SEGMENTS):
        stats, imgs = references(segment)
        rows.append(stats)
        print(
            segment,
            stats["common"],
            stats["ink"],
            stats["plain"],
            stats["registered"],
            flush=True,
        )
        for j, im in enumerate(imgs):
            title = (
                "IR reference" if segment.endswith("tifxyz") else "native reference",
                "plain scale",
                "half-cell corrected",
            )[j]
            draw.text(
                (j * 296 + 3, i * 316 + 3), segment[15:19] + " / " + title, fill="white"
            )
            page.paste(im, (j * 296, i * 316 + 22))
    Path("results").mkdir(exist_ok=True)
    page.save("results/references.png")
    Path("results/references.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
