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


def starts(n):
    if n < SIZE:
        raise ValueError("field smaller than one tile")
    yield from range(0, n - SIZE, 192)
    yield n - SIZE


def regions(keep):
    for y in starts(keep.shape[0]):
        for x in starts(keep.shape[1]):
            if keep[y : y + SIZE, x : x + SIZE].any():
                yield y, x


def separate(keep, mini):
    """Exclude any pixel with even one contributing input that intersects Mini."""
    mask = keep.copy()
    for y, x in regions(keep):
        if abs(y - mini[0]) < SIZE and abs(x - mini[1]) < SIZE:
            mask[y : y + SIZE, x : x + SIZE] = False
    return mask


def reference(c):
    path = ROOT / "labels" / (c["sid"] + ".npy")
    verify(path, c["label_sha256"])
    return np.load(path, mmap_mode="r")


def predict(ct, keep, readers):
    """Lite edge alignment and probability blend. No mask or neighbor data enter a tile."""
    if ct.shape != (17, *keep.shape) or ct.dtype != np.uint8:
        raise ValueError("expected native 17-plane CT")
    h = np.hanning(SIZE).astype("f4")
    win = np.maximum(np.outer(h, h), 1e-3)
    sums = np.zeros((len(readers), *keep.shape), "f4")
    norm = np.zeros(keep.shape, "f4")
    for y, x in regions(keep):
        r = np.s_[y : y + SIZE, x : x + SIZE]
        a = ct[:, r[0], r[1]].astype("f4")
        xnorm = ((a - a.mean()) / max(float(a.std()), 1e-6))[None, None]
        for k, reader in enumerate(readers):
            logits = reader(xnorm)
            if logits.shape != (SIZE, SIZE) or not np.isfinite(logits).all():
                raise ValueError("invalid tile logits")
            p = 1 / (1 + np.exp(-np.clip(logits, -40, 40)))
            sums[k][r] += p * win
        norm[r] += win
    weights = norm[keep]
    if not weights.size or weights.min() <= 0:
        raise ValueError("uncovered reference")
    return sums[:, keep] / weights
