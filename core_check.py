"""Check whether a training-mask exclusion identifies wrong labels, not just rare ones."""

import csv
import json
import tempfile
from pathlib import Path

import numpy as np
import tifffile
import zarr
from PIL import Image, ImageDraw
from scipy.ndimage import maximum_filter

from blocks import classes, shift
from controls import CASES, get_control
from core_data import GAP, HOME, RADIUS, interior
from mask_check import area_at
from references import SEGMENTS
from sources import S3, SRC, digest, fetch


def masks(seg):
    folder = SRC / "references" / seg
    if seg in CASES["0841"]:
        _, _, valid, truth, _ = get_control("0841", seg)
        source = f"PHerc0841/segments/{seg}/ink-detection/PHerc0841-{seg[:14]}-2.403um-0.22m-77keV-volume-20260319124803-20260417190342-new_canon_autoresearch_recipe-tile256-stride128.tif"
        fetch(S3 + source, folder / "teacher.tif")
    elif seg.endswith("tifxyz"):
        with Image.open(folder / "truth_ink.png") as im:
            truth = np.asarray(im) > 0
        with Image.open(folder / "truth_noink.png") as im:
            valid = truth | (np.asarray(im) > 0)
    else:
        valid = zarr.open_array(folder / "supervision.zarr/0", mode="r")[:] > 0
        truth = zarr.open_array(folder / "inklabels.zarr/0", mode="r")[:] > 0
    path = folder / "teacher.tif"
    with tifffile.TiffFile(path) as f:
        fine = f.pages[0].shape
    delta = np.rint(shift({"native_hw": truth.shape, "fine_hw": fine})).astype(int)[
        :, None
    ]
    # Compute targets on a halo larger than the erosion radius. The human
    # annotation boundary itself must not cause a teacher pixel to be ignored.
    rows = np.zeros_like(truth, dtype="u1")
    before = np.zeros_like(rows)
    with tempfile.TemporaryDirectory(dir=HOME) as tmp:
        raw = classes(seg[:14]) if seg.endswith("tifxyz") else None
        if raw is None:
            teacher = tifffile.imread(path, out=Path(tmp) / "teacher.raw", maxworkers=2)
        for y in range(0, len(valid), 512):
            start = max(0, y - RADIUS)
            halo = maximum_filter(
                valid[start : y + 512 + RADIUS], 2 * RADIUS + 1, mode="constant"
            )
            rc = np.array(np.nonzero(halo[y - start : y - start + 512]))
            rc[0] += y
            rc = rc[:, np.all(rc + delta < np.asarray(valid.shape)[:, None], axis=0)]
            if not rc.shape[1]:
                continue
            for off, target in ((0, before), (delta, rows)):
                if raw is not None:
                    z = raw[tuple(rc + off)]
                    value = np.where(z & 1, (z + 1) // 2, 0)
                else:
                    scores = area_at(teacher, rc + off, truth.shape)
                    value = np.where(scores >= 128, 2, np.where(scores <= 64, 1, 0))
                target[tuple(rc)] = value
        if raw is None:
            del teacher
    rows[before == 0] = 0
    before[rows == 0] = 0
    return truth, valid, before, rows, interior(rows), digest(path)


def count(truth, valid, pred):
    a = pred[valid]
    b = truth[valid].astype("u1")
    # Never count a withheld label as a correct negative.
    tn, fn, fp, tp = map(int, np.bincount((a * 2 + b).astype(int), minlength=6)[2:])
    n = tn + fn + fp + tp
    return {
        "n": n,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "ink_precision": tp / (tp + fp),
        "error": (fp + fn) / n,
        "ink_coverage": (tp + fn) / int(b.sum()),
        "ink_recovered": tp / int(b.sum()),
        "negative_coverage": (tn + fp) / (len(b) - int(b.sum())),
    }


def witness_check(pairs, predictions):
    """Two pseudo-labels vs their own annotations. Never force a common truth."""
    proposed = np.stack([predictions[s] for s in ("a", "b")])
    truth = np.array([[int(r[f"{s}_ink"]) + 1 for r in pairs] for s in ("a", "b")])
    valid = (proposed > 0).all(0) & (
        np.array([float(r["distance"]) for r in pairs]) < GAP
    )
    result = {}
    for label, conflict in [("agree", False), ("conflict", True)]:
        keep = valid & ((proposed[0] != proposed[1]) == conflict)
        result[label] = {
            "pairs": int(keep.sum()),
            "incorrect_endpoints": int((proposed[:, keep] != truth[:, keep]).sum()),
            "different_references": int((truth[0, keep] != truth[1, keep]).sum()),
        }
    return result


def evaluate():
    reports = []
    with Path("results/v3-overlap.csv").open() as f:
        overlap = list(csv.DictReader(f))
    witnesses = {}
    pictures = []
    for seg in (*SEGMENTS, *CASES["0841"]):
        y, valid, old, new, core, sha = masks(seg)
        for side in ("a", "b"):
            if seg[:14] == overlap[0][side + "_sid"]:
                rc = np.array(
                    [[int(p[side + "_row"]), int(p[side + "_col"])] for p in overlap]
                )
                witnesses[side] = new[tuple(rc.T)]
        obj = (
            "0841"
            if seg in CASES["0841"]
            else "0343P"
            if seg.endswith("tifxyz")
            else "0139"
        )
        r = {
            "object": obj,
            "segment": seg,
            "teacher_sha256": sha,
            "reference": int(valid.sum()),
            "reference_ink": int(y[valid].sum()),
        }
        for key, a in [("resize", old), ("registered", new), ("inside", core)]:
            r[key] = count(y, valid, a)
        full, keep = r["registered"], r["inside"]
        # Identical class counts under sampling uniformly within each predicted
        # class. This isolates quality from simply throwing away more positives.
        expected = full["fn"] * (keep["tn"] + keep["fn"]) / (
            full["tn"] + full["fn"]
        ) + full["fp"] * (keep["tp"] + keep["fp"]) / (full["tp"] + full["fp"])
        r["matched_random_errors"] = expected
        r["avoided_vs_random"] = expected - keep["fp"] - keep["fn"]
        r["retained_fraction"] = keep["n"] / full["n"]
        reports.append(r)
        print(
            seg,
            round(r["retained_fraction"], 3),
            round(full["ink_precision"], 3),
            round(keep["ink_precision"], 3),
            round(r["avoided_vs_random"]),
            flush=True,
        )
        origins = np.argwhere(valid & y) // 512
        unique, weights = np.unique(origins, axis=0, return_counts=True)
        row, col = np.minimum(
            unique[np.argmax(weights)] * 512, np.array(valid.shape) - 512
        )
        s = np.s_[row : row + 512, col : col + 512]
        r["crop_rc"] = [int(row), int(col)]
        strip = []
        for target in (new, core):
            colors = np.array(
                [
                    [16, 43, 62],
                    [18, 22, 26],
                    [238, 238, 238],
                    [255, 136, 59],
                    [64, 173, 255],
                ],
                "u1",
            )
            act = target[s]
            idx = np.where(
                (act == 0) | ~valid[s],
                0,
                np.where((act == 2) == y[s], act, np.where(act == 2, 3, 4)),
            )
            strip.append(Image.fromarray(colors[idx]).resize((211, 211)))
        pictures.append(
            (obj + " " + (seg[15:19] if obj == "0139" else seg[:14]), strip)
        )
        del y, valid, old, new, core
    Path("results/core-check.json").write_text(
        json.dumps(reports, indent=2, allow_nan=False) + "\n"
    )
    Path("results/core-witness.json").write_text(
        json.dumps(witness_check(overlap, witnesses), indent=2) + "\n"
    )
    page = Image.new("RGB", (3 * 440, 782), "#0e1114")
    pen = ImageDraw.Draw(page)
    pen.text(
        (10, 8),
        "Registered  /  interior     |     White: matched ink     Orange: extra     Blue: missed     Navy: not scored (including withheld)",
        fill="white",
        font_size=18,
    )
    for i, (label, strip) in enumerate(pictures):
        x = i % 3 * 440 + 6
        y = i // 3 * 247 + 35
        pen.text((x, y + 2), label, fill="white", font_size=16)
        for k, p in enumerate(strip):
            page.paste(p, (x + 215 * k, y + 25))
    page.save("results/core-check.png")


if __name__ == "__main__":
    evaluate()
