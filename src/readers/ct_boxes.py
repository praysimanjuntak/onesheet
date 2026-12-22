"""Native, level-zero, half-open ZYX CT boxes."""

import itertools
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from sources import chunk, digest, volume


def coords(box):
    lo, hi = box
    return itertools.product(
        *(
            range(int(i // 128), int((j - 1) // 128 + 1))
            for i, j in zip(lo, hi, strict=True)
        )
    )


def acquire(obj, boxes):
    keys = sorted({k for box in boxes for k in coords(box)})
    if obj == "1447" and max((k[0] + 1) * 128 for k in keys) > 16198:
        raise ValueError("1447 CT chunk crosses the reserved region")
    print(obj, len(boxes), "boxes,", len(keys), "CT chunks", flush=True)

    def read(key):
        path = Path(chunk(obj, key).filename)
        if path.stat().st_size != 128**3:
            raise ValueError(f"expected raw uint8 128-cubed CT chunk: {key}")
        return "/".join(map(str, key)), digest(path)

    with ThreadPoolExecutor(12) as pool:
        hashes = dict(pool.map(read, keys))
    return {"base": volume(obj) + "/0/", "chunks": hashes}


def _window(a, b, origin):
    return tuple(slice(i, j) for i, j in zip(a - origin, b - origin, strict=True))


def region(obj, box):
    return assemble(box, lambda key: chunk(obj, key))


def assemble(box, read_block):
    lo, hi = box
    ct = np.empty(tuple(hi - lo), "u1")
    for key in coords(box):
        origin = np.array(key) * 128
        a, b = np.maximum(origin, lo), np.minimum(origin + 128, hi)

        ct[_window(a, b, lo)] = read_block(key)[_window(a, b, origin)]
    return ct
