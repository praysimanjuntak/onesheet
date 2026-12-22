"""Matched-label holdout for the background-only selection rule, PHerc1667."""

import json
import tempfile
from pathlib import Path

import numpy as np
import tifffile
import zarr
from PIL import Image, ImageDraw
from requests import HTTPError

from core_data import HOME, STEP, interior
from selector import PLAN as SELECTION
from selector import plane_counts, scores
from sources import S3, digest, fetch

PLAN = json.loads(Path(__file__).with_name("background_protocol.json").read_text())
TILE = 1024
HALO = 128


def inputs(seg):
    base = S3 + "PHerc1667/segments/" + seg + "/"
    labels = base + "ink-labels/2.399um-volume-20251217075048/20260918/"
    url = (
        base
        + "ink-detection/"
        + f"PHerc1667-{seg[:14]}-2.399um-0.22m-78keV-volume-20251217075048-20260417190342-new_canon_autoresearch_recipe-tile256-stride128.tif"
    )
    root = HOME / seg
    refs = []
    for name in ("supervision", "validation", "inklabels"):
        prefix = name + ".zarr/0/"
        try:
            fetch(labels + prefix + "zarr.json", root / prefix / "zarr.json")
        except HTTPError as exc:
            if name != "validation" or exc.response.status_code != 404:
                raise
            return (
                [],
                None,
                {
                    "segment": seg,
                    "labels": labels,
                    "reason": "No published validation array",
                },
            )
        fetch(labels + prefix + "c/0/0", root / prefix / "c/0/0")
        refs.append(zarr.open_array(root / prefix, mode="r"))
    if not all(a.shape == refs[0].shape for a in refs):
        raise ValueError(seg)
    path = fetch(url, root / "teacher.tif")
    return (
        refs,
        path,
        {"segment": seg, "teacher": url, "labels": labels, "sha256": digest(path)},
    )


def fields(tif, y, x, end_y, end_x, h, w, model):
    # Pool before scoring. Four fine pixels per side, no mesh re-projection.
    i, j = max(0, y - HALO), max(0, x - HALO)
    b, d = min(h, end_y + HALO), min(w, end_x + HALO)
    tile = tif[4 * i : 4 * b, 4 * j : 4 * d].reshape(b - i, 4, d - j, 4)
    total = tile.sum((1, 3), dtype="u2")
    mask = np.where(total >= 128 * 16, 2, np.where(total <= 64 * 16, 1, 0)).astype("u1")
    rank = scores(plane_counts(mask), model)[0]
    sl = np.s_[y - i : end_y - i, x - j : end_x - j]
    r = np.repeat(np.repeat(rank, STEP, axis=0), STEP, axis=1)
    return mask[sl], interior(mask)[sl], r[sl]


def collect(tif, refs, model):
    if tif.shape != refs[0].shape or tif.dtype != np.uint8:
        raise ValueError("teacher and labels need the same source grid")
    if HALO < STEP * (max(SELECTION["scales"]) // 2):
        raise ValueError("halo smaller than the context")
    h, w = [n // 16 * 4 for n in tif.shape]
    chunks = []
    for y in range(0, h, TILE):
        for x in range(0, w, TILE):
            a, b = min(y + TILE, h), min(x + TILE, w)
            sl = np.s_[4 * y + 2 : 4 * a : 4, 4 * x + 2 : 4 * b : 4]
            use = refs[0][sl] != 0
            if not use.any():
                continue
            use &= refs[1][sl] != 0
            if not use.any():
                continue
            r, c = np.nonzero(use)
            label = refs[2][sl][use] != 0
            raw, center, score = fields(tif, y, x, a, b, h, w, model)
            chunks.append((r + y, c + x, label, raw[use], center[use], score[use]))
    if chunks:
        return [np.concatenate(col) for col in zip(*chunks, strict=True)]
    return None


def compare_background(points):
    r, c, ink, mask, core, score = points
    eligible = np.flatnonzero(mask == 1)
    initial = core == 1
    n = int(initial.sum())
    if not n or not ink.any() or ink.all():
        return {
            "available": False,
            "n": len(ink),
            "reference_ink": int(ink.sum()),
            "negatives": n,
        }, None
    # Same descending trust, then native pixel order as selector.choose.
    order = np.lexsort((c[eligible], r[eligible], -score[eligible].astype("i4")))
    take = np.zeros(len(ink), bool)
    take[eligible[order[:n]]] = True
    if take.sum() != n or (take & (mask != 1)).any():
        raise ValueError("background budget or class changed")
    stats = {
        "available": True,
        "n": len(ink),
        "reference_ink": int(ink.sum()),
        "negatives": n,
        "unchanged_positives": int((core == 2).sum()),
        "swapped": int((initial & ~take).sum()),
        "inside_missed_ink": int(ink[initial].sum()),
        "ranked_missed_ink": int(ink[take].sum()),
    }
    # Panel location chosen from the count of supported pixels, never the outcome.
    key = (r // 512) * 100000 + (c // 512)
    windows, counts = np.unique(key, return_counts=True)
    best = windows[counts.argmax()]
    here = key == best
    stats["panel_rc"] = [int(best // 100000) * 512, int(best % 100000) * 512]
    images = []
    for active in (initial, take):
        view = np.empty((512, 512, 3), "u1")
        view[:] = (16, 43, 62)
        colors = np.array(
            [[16, 43, 62], [14, 16, 20], [255, 126, 44], [225, 225, 225]], "u1"
        )
        value = np.where(core == 2, 3, np.where(active, 1 + ink.astype("u1"), 0))
        view[r[here] % 512, c[here] % 512] = colors[value[here]]
        images.append(Image.fromarray(view).resize((245, 245)))
    return stats, images


def main():
    model = json.loads(Path("results/selector.json").read_text())
    panels = Image.new("RGB", (1024, 915), "#12171d")
    pen = ImageDraw.Draw(panels)
    pen.text(
        (10, 8),
        "Left: interior   /   Right: ranked background       Orange: reference ink labeled blank",
        font_size=18,
        fill="white",
    )
    pen.text(
        (10, 33),
        "White: unchanged positive labels       Black: correct background       Navy: not scored",
        font_size=16,
        fill="white",
    )
    reports = []
    for i, seg in enumerate(PLAN["segments"]):
        refs, path, record = inputs(seg)
        points = None
        if refs:
            with tempfile.TemporaryDirectory(dir=HOME) as folder:
                tif = tifffile.imread(
                    path, out=Path(folder) / "teacher.raw", maxworkers=2
                )
                points = collect(tif, refs, model)
                del tif
        if points is None:
            stats, images = {"available": False, "n": 0}, None
        else:
            stats, images = compare_background(points)
        record.update(stats)
        reports.append(record)
        x, y = i % 2 * 510 + 8, i // 2 * 282 + 60
        pen.text(
            (x, y),
            seg.split("-")[1][:4] + ("   no usable support" if not images else ""),
            font_size=17,
            fill="white",
        )
        if images:
            for k, image in enumerate(images):
                panels.paste(image, (x + k * 249, y + 25))
        print(seg, stats, flush=True)
    Path("results/background.json").write_text(
        json.dumps(reports, indent=2, allow_nan=False) + "\n"
    )
    panels.save("results/background.png")


if __name__ == "__main__":
    main()
