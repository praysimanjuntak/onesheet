"""Find competing native renders and make trainable interior-only labels.

All correspondences are geometric *candidates*. A close parallel trace can
still be a separate sheet. Never import the other view's label or infer blank
papyrus from a missing/ignored observation.
"""

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import minimum_filter
from scipy.spatial import cKDTree

from blocks import interpolate
from sources import ROOT, SRC, TRAIN, digest, mesh

BASE = ROOT / "canvases"
HOME = ROOT / "consensus"
PACK = HOME / "pack"
STEP = 4
RADIUS = 8
GAP = 3.5


def read_png(path):
    limit = Image.MAX_IMAGE_PIXELS
    try:
        Image.MAX_IMAGE_PIXELS = 300_000_000
        with Image.open(path) as im:
            return np.asarray(im)
    finally:
        Image.MAX_IMAGE_PIXELS = limit


def interior(label):
    """Every pixel of the square must carry this class, including its corners."""
    size = 2 * RADIUS + 1
    out = np.zeros_like(label)
    for k in (1, 2):
        ok = minimum_filter(label == k, size=size, mode="constant", cval=0)
        out[ok] = k
    return out


def pixel_centers(blocks):
    # A block index fits in int16, its native coordinate may exceed 51,000.
    return blocks.astype("i4") * STEP + 1


def lattice(sid, r, cache):
    canvas = BASE / f"{sid}.png"
    if digest(canvas) != r["sha256"]:
        raise ValueError(sid)
    # One supervised sample in each 4x4 block. Coordinates saved as block indices.
    label = read_png(canvas)[1::STEP, 1::STEP].copy()
    grid = mesh(SRC / sid)
    rc = np.argwhere(label).astype("i2")
    y = label[tuple(rc.T)]
    xyz = np.empty((len(y), 3), "f4")
    norm = np.empty_like(xyz)
    keep = np.zeros(len(y), bool)
    for off in range(0, len(rc), 200000):
        sl = slice(off, off + 200000)
        uv = pixel_centers(rc[sl])
        a, b = (uv // 20).T
        quads = np.stack(
            (grid[a, b], grid[a, b + 1], grid[a + 1, b], grid[a + 1, b + 1]), axis=1
        )
        xyz[sl], norm[sl], area = interpolate(
            quads, ((uv % 20 + 0.5) / 20).astype("f4")
        )
        keep[sl] = (area > 160) & (area < 840) & (quads > 0).all((1, 2))
    # Save independently memory-mappable arrays, not an all-scroll point cloud.
    for name, data in [("xyz", xyz), ("n", norm), ("rc", rc), ("y", y)]:
        np.save(cache / f"{sid}-{name}.npy", data[keep])
    ok = xyz[keep]
    return ok.min(0), ok.max(0), label.shape


def neighbors(a, b, tree):
    """Mutual bounded query. Only reverse-query the subset with a candidate."""
    d, j = tree.query(b["xyz"], distance_upper_bound=GAP)
    ib = np.flatnonzero(d < GAP)
    ia = j[ib]
    if not len(ia):
        return ia, ib, d[ib]
    aligned = (a["n"][ia] * b["n"][ib]).sum(1) > 0.98
    ia, ib = ia[aligned], ib[aligned]
    if len(ia):
        reverse = cKDTree(b["xyz"]).query(a["xyz"][ia], distance_upper_bound=GAP)[1]
        mutual = ib == reverse
        ia, ib = ia[mutual], ib[mutual]
    return ia, ib, d[ib]


def compare(ids, cache, meta, obj):
    def load(s):
        return {
            name: np.load(cache / f"{s}-{name}.npy", mmap_mode="r")
            for name in ("xyz", "n", "rc", "y")
        }

    groups = {s: load(s) for s in ids}
    flags = {s: np.zeros(meta[s][2], "u1") for s in ids}
    rows = []
    for k, left in enumerate(ids):
        a = groups[left]
        lo, hi, _ = meta[left]
        tree = cKDTree(a["xyz"])
        for right in ids[k + 1 :]:
            b = groups[right]
            low, high, _ = meta[right]
            if np.any((hi + GAP < low) | (high + GAP < lo)):
                continue
            i, j, d = neighbors(a, b, tree)
            if not len(i):
                continue
            conflict = a["y"][i] != b["y"][j]
            status = np.where(conflict, 2, 1).astype("u1")
            for sid, g, ix in ((left, a, i), (right, b, j)):
                # Each endpoint is unique within this comparison. A conflict
                # in any comparison wins over agreement in a third view.
                pos = tuple(g["rc"][ix].T)
                flags[sid][pos] |= status
            # Keep the actual UV links, not just a color on each 2D canvas.
            # Coordinates are in pixels; no change of origin on round-trip.
            np.savez_compressed(
                PACK / f"{left}-{right}.npz",
                a=pixel_centers(a["rc"][i]),
                b=pixel_centers(b["rc"][j]),
                class_a=a["y"][i],
                class_b=b["y"][j],
                gap=d.astype("f2"),
            )
            hist = np.bincount((a["y"][i] - 1) * 2 + b["y"][j] - 1, minlength=4)
            rows.append(
                {
                    "object": obj,
                    "a": left,
                    "b": right,
                    "n": len(i),
                    "discordant": int(conflict.sum()),
                    "both_ink": int(hist[3]),
                    "a_only": int(hist[2]),
                    "b_only": int(hist[1]),
                    "both_blank": int(hist[0]),
                    "median_gap": float(np.median(d)),
                }
            )
        del tree
    return flags, rows


def filter_mask(sid, flags):
    labels = read_png(BASE / f"{sid}.png")
    risk = interior(labels)
    before = int(np.count_nonzero(risk))
    # An endpoint quarantines its own 4x4 cell, not the rest of the patch.
    for y in range(0, len(flags), 128):
        moved = flags[y : y + 128]
        field = np.repeat(np.repeat(moved, STEP, axis=1), STEP, axis=0)
        region = risk[y * STEP : (y + 128) * STEP]
        region[field >= 2] = 0
    path = PACK / f"{sid}.png"
    Image.fromarray(risk).save(path, compress_level=2)
    witness = PACK / f"{sid}-views.png"
    Image.fromarray(flags).save(witness, compress_level=3)
    count = np.bincount(risk.ravel(), minlength=3)
    return {
        "sid": sid,
        "input": int(np.count_nonzero(labels)),
        "interior": before,
        "core": int(count[1] + count[2]),
        "ink": int(count[2]),
        "background": int(count[1]),
        "match_sites": int(np.count_nonzero(flags)),
        "conflict_sites": int(np.count_nonzero(flags >= 2)),
        "sha256": digest(path),
        "views_sha256": digest(witness),
    }


def write_csv(name, rows):
    with (PACK / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def crop_targets():
    tiles = json.loads((ROOT / "v3/train/tiles.json").read_text())
    targets = np.empty((len(tiles), 384, 384), "u1")
    for sid in sorted({t["sid"] for t in tiles}):
        core = read_png(PACK / f"{sid}.png")
        data = np.load(ROOT / "v3/train" / f"{sid}.npy", mmap_mode="r")
        for i, t in enumerate(tiles):
            if t["sid"] != sid:
                continue
            y, x = t["y"], t["x"]
            target = core[y : y + 384, x : x + 384]
            raw = data[t["index"], 22]
            if not target.any() or np.any((target != 0) & (target != raw)):
                raise ValueError(t)
            targets[i] = target
        del core
    np.savez_compressed(PACK / "targets.npz", labels=targets)
    print("core training counts", np.bincount(targets.ravel()), flush=True)


def main():
    from tempfile import TemporaryDirectory

    PACK.mkdir(parents=True, exist_ok=True)
    with (BASE / "canvases.csv").open() as f:
        rows = {r["sid"]: r for r in csv.DictReader(f)}
    all_pairs = []
    all_masks = []
    for obj in TRAIN:
        ids = sorted(s for s, r in rows.items() if r["scroll"] == "PHerc" + obj)
        with TemporaryDirectory(dir=HOME) as scratch:
            cache = Path(scratch)
            meta = {s: lattice(s, rows[s], cache) for s in ids}
            flags, pairs = compare(ids, cache, meta, obj)
        stats = [{"object": obj, **filter_mask(s, flags[s])} for s in ids]
        print(
            obj,
            len(pairs),
            "overlaps",
            sum(p["n"] for p in pairs),
            "pairs",
            sum(p["discordant"] for p in pairs),
            "disagree",
            sum(p["core"] for p in stats),
            "core",
            flush=True,
        )
        all_pairs += pairs
        all_masks += stats
        del flags
    write_csv("overlap.csv", all_pairs)
    write_csv("core.csv", all_masks)
    crop_targets()
    for name in ("core.csv", "overlap.csv"):
        (Path("results") / name).write_bytes((PACK / name).read_bytes())


if __name__ == "__main__":
    main()
