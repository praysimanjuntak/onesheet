"""Fixed OneSheet Bench full geometry. The scorer needs only Python and NumPy."""

import json
from pathlib import Path

import numpy as np

from bench import ROOT
from bench_precision import verify

PLAN = json.loads(Path(__file__).with_name("field_protocol.json").read_text())
METHODS = ("fp32", "static", "dynconv")
HOME = Path("data/field")
RESULTS = Path("results")
SIZE = 256


def cases():
    for name, sha in PLAN["pins"].items():
        verify(Path(name) if "/" in name else Path(__file__).with_name(name), sha)
    full = json.loads((RESULTS / "bench-cases.json").read_text())
    mini = {r["sid"]: r for r in json.loads((RESULTS / "bench-mini.json").read_text())}
    for c in full:
        yield c, mini[c["sid"]]["offset_yx"]


def starts(n, size=SIZE):
    if n < size:
        raise ValueError("field smaller than one tile")
    yield from range(0, n - size, size * 3 // 4)
    yield n - size


def regions(keep, size=SIZE):
    for y in starts(keep.shape[0], size):
        for x in starts(keep.shape[1], size):
            if keep[y : y + size, x : x + size].any():
                yield y, x


def separate(keep, mini, size=SIZE):
    """Exclude any pixel with an input tile that intersects the fixed 256px Mini."""
    mask = keep.copy()
    for y, x in regions(keep, size):
        if -size < y - mini[0] < SIZE and -size < x - mini[1] < SIZE:
            mask[y : y + size, x : x + size] = False
    return mask


def reference(c):
    path = ROOT / "labels" / (c["sid"] + ".npy")
    verify(path, c["label_sha256"])
    return np.load(path, mmap_mode="r")


def _zscore(tile):
    a = tile.astype("f4")
    return (a - a.mean()) / max(float(a.std()), 1e-6)


def predict(ct, keep, readers, *, size=SIZE, normalize=_zscore):
    """Lite edge alignment and probability blend. No mask or neighbor data enter a tile."""
    if ct.shape != (17, *keep.shape) or ct.dtype != np.uint8:
        raise ValueError("expected native 17-plane CT")
    h = np.hanning(size).astype("f4")
    win = np.maximum(np.outer(h, h), 1e-3)
    sums = np.zeros((len(readers), *keep.shape), "f4")
    norm = np.zeros(keep.shape, "f4")
    for y, x in regions(keep, size):
        r = np.s_[y : y + size, x : x + size]
        xnorm = normalize(ct[:, r[0], r[1]])[None, None]
        for k, reader in enumerate(readers):
            logits = reader(xnorm)
            if logits.shape != (size, size) or not np.isfinite(logits).all():
                raise ValueError("invalid tile logits")
            p = 1 / (1 + np.exp(-np.clip(logits, -40, 40)))
            sums[k][r] += p * win
        norm[r] += win
    weights = norm[keep]
    if not weights.size or weights.min() <= 0:
        raise ValueError("uncovered reference")
    return sums[:, keep] / weights
