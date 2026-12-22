"""OneSheet Halo. Load one PHerc0814 shard and assemble just the requested CT window."""

import hashlib
import json
from pathlib import Path

import numpy as np

HOME = Path("data/halo")
PROTOCOL = Path(__file__).with_name("halo_protocol.json")
PLAN = json.loads(PROTOCOL.read_text())
MANIFEST = Path("results/halo-data.json")


def pinned(name):
    return Path(name) if "/" in name else Path(__file__).with_name(name)


def layout(centers, origins, indices):
    """Reject gaps, rotated layouts and negative indices before gathering CT."""
    if (
        indices.shape != (len(centers), 3, 3)
        or not np.issubdtype(indices.dtype, np.integer)
        or not np.array_equal(np.unique(indices), np.arange(len(origins)))
    ):
        raise ValueError("invalid tile index")
    offsets = (np.indices((3, 3)).transpose(1, 2, 0) - 1) * 128
    if not np.array_equal(origins[indices], centers[:, None, None] + offsets):
        raise ValueError("misaligned context")


def load(sid):
    manifest = json.loads(MANIFEST.read_text())
    spec = manifest["segments"][sid]
    path = HOME / (sid + ".npz")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != spec["sha256"]:
            raise ValueError("changed Halo shard: " + sid)
    with np.load(path, allow_pickle=False) as z:
        d = dict(z)
    layout(d["origin_yx"], d["tile_yx"], d["tiles"])
    return d


def window(shard, i):
    """Return [17,384,384] CT. Both [128,128] masks align with [:,128:256,128:256]."""
    out = np.empty((17, 384, 384), dtype=np.uint8)
    grid = out.reshape(17, 3, 128, 3, 128)
    for (row, col), tile in np.ndenumerate(shard["tiles"][i]):
        grid[:, row, :, col, :] = shard["ct"][tile]
    return out
