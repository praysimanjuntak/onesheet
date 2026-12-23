"""Read a public tifxyz vertex grid; write labelled pieces of it as new tifxyz folders."""

import hashlib
import json
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import numpy as np
import tifffile
from scipy import ndimage

from pieces import EIGHT, quad_mask
from sources import fetch

BASE = "https://huggingface.co/buckets/scrollprize/datasets/resolve/spiral/PHercParis4/unverified_patches/"


def patch(root, key, files):
    if (
        Path(key).name != key
        or key in ("", "..")
        or not {"x.tif", "y.tif", "z.tif"}
        <= files.keys()
        <= {"x.tif", "y.tif", "z.tif", "mask.tif"}
    ):
        raise ValueError("unexpected source patch or coordinate files")
    for name, sha in files.items():
        fetch(BASE + key + "/" + name, root / name, sha)
    return coordinates(root, "mask.tif" in files)


def read_grid(folder: Path, *, rewrite=True, about=False) -> np.ndarray:
    """Float64 H x W x XYZ vertices of a scale-0.05 tifxyz, NaN where masked or missing.

    With `rewrite`, refuse annotated folders: a new mesh made from them would drop those files.
    With `about`, a vertex every 18 to 22 voxels will do.
    """
    meta = json.loads((folder / "meta.json").read_text())
    if not isinstance(meta, dict) or meta.get("format") != "tifxyz":
        raise ValueError("meta.json must describe a tifxyz surface")
    scale = meta.get("scale")
    # VC3D stores 0.05 as float32: 0.05000000074505806.
    if not (
        isinstance(scale, list)
        and len(scale) == 2
        and all(
            type(s) is float
            and (np.float32(s) == np.float32(0.05) or about and 1 / 22 <= s <= 1 / 18)
            for s in scale
        )
    ):
        raise ValueError("meta.json scale must be [0.05, 0.05]")
    if rewrite and any(
        (folder / name).exists() for name in ("winding.tif", "overlapping.json")
    ):
        raise ValueError("winding.tif or overlapping.json annotations would be lost")
    return coordinates(folder, (folder / "mask.tif").exists(), strict=True)


def coordinates(folder, use_mask, *, strict=False):
    """Source-coordinate reader shared with the frozen SwitchBench geometry."""
    x, y, z = (tifffile.imread(folder / f"{axis}.tif") for axis in "xyz")
    if x.ndim != 2 or not x.size or y.shape != x.shape or z.shape != x.shape:
        raise ValueError("x/y/z.tif must be equal-sized nonempty 2D grids")
    xyz = np.stack((x, y, z), axis=-1, dtype="f8")
    invalid = (xyz == -1).any(2) | (xyz <= 0).all(2)
    if use_mask:
        # Validity is sample 0 of page 0; VC3D may append a rendered page.
        mask = tifffile.imread(folder / "mask.tif", key=0)
        if mask.ndim == 3:
            mask = mask[..., 0]
        h, w = x.shape
        if mask.ndim != 2 or not mask.size or mask.shape[0] % h or mask.shape[1] % w:
            raise ValueError("mask.tif is not an integer multiple of the vertex grid")
        dy, dx = mask.shape[0] // h, mask.shape[1] // w
        if strict:
            # Native object ingest requires every sample of the block to be valid.
            invalid |= ~(mask.reshape(h, dy, w, dx) >= 255).all((1, 3))
        else:
            invalid |= mask[::dy, ::dx] == 0
    nonfinite = ~np.isfinite(xyz).all(2)
    if strict and (nonfinite & ~invalid).any():
        raise ValueError("x/y/z.tif have nonfinite unmasked vertices")
    xyz[invalid | nonfinite] = np.nan
    return xyz


def write_pieces(dest: Path, name: str, xyz, labels, **scan) -> int:
    """Write each positive label of an H x W vertex map as a cropped tifxyz in new dest.

    A label names finite vertices whose quads (four corners with that label) form one
    8-connected group. `scan` adds to or replaces the metadata. Returns the number of pieces.
    """
    xyz, labels = np.asarray(xyz), np.asarray(labels)
    if (
        xyz.ndim != 3
        or xyz.shape[2] != 3
        or labels.shape != xyz.shape[:2]
        or labels.dtype.kind not in "iu"
        or (labels < 0).any()
    ):
        raise ValueError("expected H x W x 3 xyz and matching nonnegative int labels")
    pieces = []
    for i, box in enumerate(ndimage.find_objects(labels), 1):
        if box is None:
            continue
        own = labels[box] == i
        quads = quad_mask(own)
        groups = ndimage.label(quads, EIGHT)[1]
        if groups != 1:
            raise ValueError(f"label {i} has {groups} 8-connected quad groups, not 1")
        if not np.isfinite(xyz[box][own]).all():
            raise ValueError(f"label {i} names nonfinite vertices")
        pieces.append((i, box, int(quads.sum())))
    dest.mkdir(parents=True)
    for i, box, quads in pieces:
        own = labels[box] == i
        grid = np.full((3, *own.shape), -1, "f4")
        grid[:, own] = xyz[box][own].T
        folder = dest / f"piece_{i:06d}.tifxyz"
        folder.mkdir()
        for axis, plane in zip("xyz", grid):
            tifffile.imwrite(folder / f"{axis}.tif", plane)
        points = grid[:, own]
        rows, columns = scan.get("scale", (0.05, 0.05))
        # Re-exporting the same geometry must not silently double its fit weight.
        fingerprint = hashlib.sha256(grid.astype("<f4", copy=False)).hexdigest()
        identity = uuid5(NAMESPACE_URL, f"onesheet:paris4:{own.shape}:{fingerprint}")
        meta = {
            "scale": [0.05, 0.05],
            "bbox": [points.min(1).tolist(), points.max(1).tolist()],
            "area_vx2": quads / (rows * columns),
            "area_cm2": quads * (20 * 9.6) ** 2 / 1e8,  # a quad spans 192 microns
            "format": "tifxyz",
            "type": "seg",
            "uuid": str(identity),
            "name": f"onesheet-{Path(name).name}-piece-{i:06d}",
            "source": Path(name).name,
            "onesheet_origin_rc": [box[0].start, box[1].start],
            "onesheet_id": i,
            # The labels were eroded exactly once, before selection.
            "spiral_patch_erode_cells": 0,
            **scan,
        }
        with (folder / "meta.json").open("x") as stream:
            json.dump(meta, stream, indent=4)
    return len(pieces)
