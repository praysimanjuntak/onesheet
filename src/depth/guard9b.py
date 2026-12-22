"""Exclude transformed STOS input boxes, not just labels, from the 9B holdout."""

from functools import cache
from pathlib import Path

import numpy as np

SCAN = "20250521125136"


def bounds_zyx(quads):
    """Enclose every valid bilinear patch and its 32-voxel guard; integer high is exclusive."""
    lo = np.floor(quads.min(axis=1)[:, ::-1]) - 32
    hi = np.ceil(quads.max(axis=1)[:, ::-1]) + 33
    return np.column_stack((lo, hi)).astype(np.int32)


class Guard:
    def __init__(self, boxes):
        self.boxes = boxes[np.argsort(boxes[:, 0])]
        self.span = int((boxes[:, 3] - boxes[:, 0]).max())

    def intersects(self, bbox):
        """STOS bbox: (z0,y0,x0,z1,y1,x1), after rotation, zoom and tile alignment."""
        z, y, x, end_z, end_y, end_x = bbox
        first, stop = np.searchsorted(self.boxes[:, 0], (z - self.span + 1, end_z))
        if first >= stop:
            return False
        _, y0, x0, z1, y1, x1 = self.boxes[first:stop].T
        return bool(
            ((z1 > z) & (y1 > y) & (y0 < end_y) & (x1 > x) & (x0 < end_x)).any()
        )


@cache
def _guard():
    with np.load(Path(__file__).with_name("holdout.npz")) as data:
        return Guard(data["boxes_zyx"])


def reserved_9b(spec, bbox):
    """OneSheet STOS manifest at native resolution. Leave other scrolls alone."""
    if spec.name != "PHerc0009B":
        return False
    if str(spec.resolution) != "0" or SCAN not in str(spec.volume):
        raise ValueError(f"expected PHerc0009B scan {SCAN} at level 0")
    return _guard().intersects(bbox)


def build():
    import shutil

    from blocks import cells
    from sources import EXCLUDE, SRC, fetch, mesh, mesh_url

    base = mesh_url("0009B", f"{EXCLUDE}-auto_grown_20250919060642061")
    digests = (
        "c5b9c771de22f3e9ef8e785ef58d7e5e1eb0decc5712af3ad307cfdc02602091",
        "04182f479486054773ac0a2d53dafb81ede1697a1269a1c11b7e993f8aa8ebde",
        "f9a605c29a8e85f8b03d0ab193381b222596199a56eb564ef27656eda40e3bc7",
    )
    for axis, sha in zip("xyz", digests, strict=True):
        fetch(f"{base}{axis}.tif", SRC / EXCLUDE / f"{axis}.tif", sha)
    _, quads = cells(mesh(SRC / EXCLUDE))
    if len(quads) != 58735:
        raise ValueError("unexpected 9B holdout coverage")
    dest = Path("data/depth/guard9b")
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / "holdout.npz", boxes_zyx=bounds_zyx(quads))
    shutil.copyfile(__file__, dest / "guard9b.py")
    print(f"{dest}: {len(quads):,} protected quads on {SCAN}, level 0")


if __name__ == "__main__":
    build()
