"""Registered 2D companion labels, cropped to the training side of each split.

These are broader than the 3D anchors: geometry-valid mesh cells, not paired
or CT-snapped points. Output PNG 0 ignore, 1 no_ink, 2 ink. Optional sparse
middle-plane Zarr materialization for the community ink_9um training recipe.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import zarr
from PIL import Image

from blocks import cells, classes, protected, shift
from sources import EXCLUDE, ROOT, S3, SRC, catalog, digest, mesh


def permitted(xyz, limit, banned):
    rc, quads = cells(xyz)
    good = (quads[:, :, 2].max(1) < limit) & (np.ptp(quads, axis=1) < 44).all(1)
    if banned:
        # Conservatively remove every cell whose entire box isn't clear of
        # the protected region, even if the actual bilinear patch would miss it.
        lo = (quads.min(1) // 128).astype(int)
        hi = (quads.max(1) // 128).astype(int)
        guard = np.zeros(
            tuple(np.maximum(np.max(list(banned), axis=0), hi.max(0)) + 1), bool
        )
        guard[tuple(np.asarray(list(banned)).T)] = True
        for pick in np.ndindex(2, 2, 2):
            indices = np.where(pick, hi, lo)
            good &= ~guard[tuple(indices.T)]
    result = np.zeros(xyz.shape[:2], bool)
    result[tuple(rc[good].T)] = True
    return result


def register(mask, valid, delta):
    # Canvas pixel p is at grid (p+.5)/20. Only keep pixels supported by both
    # old and corrected masks. No wrap-around, no new negative background.
    dy, dx = map(int, np.rint(delta))
    h, w = mask.shape
    out = np.zeros_like(mask)
    stop = w - dx
    x = np.arange(stop) // 20
    for y in range(0, h - dy, 256):
        end = min(h - dy, y + 256)
        before = mask[y:end, :stop]
        moved = mask[y + dy : end + dy, dx:]
        keep = valid[np.arange(y, end)[:, None] // 20, x] & ((before & moved & 1) != 0)
        out[y:end, :stop] = np.where(keep, (moved + 1) // 2, 0)
    return out


def build(out):
    out.mkdir(parents=True, exist_ok=True)
    geo = json.loads((SRC / "geometry.json").read_text())
    sites = json.loads((ROOT / "blocks.json").read_text())
    limits = {r["scroll"]: r["boundary"] * 128 for r in sites}
    excluded = protected()
    records = []
    for sid, r in catalog().items():
        if sid == EXCLUDE:
            continue
        obj = r["object"]
        xyz = mesh(SRC / sid)
        good = permitted(xyz, limits[obj], excluded if obj == "0009B" else None)
        delta = shift(geo[sid])
        orig = classes(sid)
        result = register(orig, good, delta)
        counts = np.bincount(result.ravel(), minlength=3)
        changed = 0
        for y in range(0, len(result), 256):
            block = result[y : y + 256]
            changed += int(
                np.count_nonzero((block != 0) & (block != (orig[y : y + 256] + 1) // 2))
            )
        del orig
        if not counts[2] or not counts[1]:
            raise ValueError(f"{sid} lacks either class")
        path = out / (sid + ".png")
        Image.fromarray(result).save(path, compress_level=2)
        del result
        records.append(
            {
                "scroll": "PHerc" + obj,
                "sid": sid,
                "name": r["segment"],
                "source": S3 + r["surface_volume_s3"],
                "canvas": r["canvas_zyx"],
                "plane": r["label_z"],
                "z_stop": limits[obj],
                "dy": round(delta[0]),
                "dx": round(delta[1]),
                "ink": int(counts[2]),
                "no_ink": int(counts[1]),
                "changed": changed,
                "sha256": digest(path),
            }
        )
    with (out / "canvases.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    print(
        "training canvases",
        len(records),
        "ink and no ink",
        sum(r["ink"] for r in records),
        sum(r["no_ink"] for r in records),
        "changed",
        sum(r["changed"] for r in records),
    )


def materialize(src, output, sid):
    with (src / "canvases.csv").open() as f:
        records = list(csv.DictReader(f))
    if sid is not None:
        records = [r for r in records if r["sid"] == sid]
        if not records:
            raise ValueError(f"unknown segment {sid}")
    for r in records:
        path = src / (r["sid"] + ".png")
        if digest(path) != r["sha256"]:
            raise ValueError(f"checksum mismatch: {path}")
        d, h, w = map(int, r["canvas"].split("x"))
        plane = int(r["plane"])
        out = output / r["scroll"].removeprefix("PHerc") / r["name"]
        with Image.open(path) as im:
            if im.size != (w, h):
                raise ValueError("canvas size mismatch")
            arrays = []
            for label in ("inklabels", "supervision_mask"):
                group = zarr.open_group(
                    out / (r["name"] + "_" + label + ".zarr"), mode="w-", zarr_format=2
                )
                arrays.append(
                    group.create_array(
                        "0",
                        shape=(d, h, w),
                        chunks=(d, 128, 128),
                        dtype="u1",
                        fill_value=0,
                    )
                )
            for y in range(0, h, 512):
                sub = np.asarray(im.crop((0, y, w, min(y + 512, h))))
                for x in range(0, w, 512):
                    part = sub[:, x : x + 512]
                    if part.any():
                        sl = np.s_[plane, y : y + part.shape[0], x : x + part.shape[1]]
                        arrays[0][sl] = (part == 2).astype("u1") * 255
                        arrays[1][sl] = (part > 0).astype("u1") * 255
        print("materialized", r["sid"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("build", "zarr"))
    cli.add_argument("--folder", type=Path, default=ROOT / "canvases")
    cli.add_argument("--output", type=Path, default=ROOT / "dense")
    cli.add_argument("--sid")
    args = cli.parse_args()
    if args.mode == "build":
        build(args.folder)
    else:
        # The largest verified source canvas is 5400 x 51780.
        Image.MAX_IMAGE_PIXELS = 5400 * 51780
        materialize(args.folder, args.output, args.sid)
