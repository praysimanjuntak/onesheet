"""Screen short same-winding links at 9.6 µm. Rejection means abstain, not blank."""

import hashlib
import itertools
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from sources import S3, session

HOME = Path("data/winding")
PLAN = Path(__file__).with_name("bridge_protocol.json")


def inside(delta):
    distance = np.linalg.norm(delta, axis=-1)
    return (distance >= 6) & (distance <= 32)


def normals(cubes):
    """Principal structure tensor axis (XYZ), and relative eigengap, from ZYX CT."""
    if cubes.ndim != 4 or cubes.shape[1:] != (19, 19, 19):
        raise ValueError("expected N × 19 × 19 × 19 CT cutouts")
    g = np.exp(-0.5 * (np.arange(-9, 10, dtype="f4") / 4) ** 2)
    weights = np.sqrt(np.einsum("i,j,k->ijk", g, g, g)).reshape(-1, 1)
    axis = np.empty((len(cubes), 3), "f4")
    strength = np.empty(len(cubes), "f4")
    for i in range(0, len(cubes), 128):
        sl = slice(i, i + 128)
        smoothed = gaussian_filter(cubes[sl], 1.4, axes=(1, 2, 3), output="f4")
        grad = np.stack(np.gradient(smoothed, axis=(3, 2, 1)), axis=-1)
        grad = grad.reshape(len(smoothed), -1, 3)
        grad *= weights
        val, vec = np.linalg.eigh(grad.transpose(0, 2, 1) @ grad)
        axis[sl] = vec[:, :, -1]
        strength[sl] = (val[:, 2] - val[:, 1]) / np.maximum(val[:, 2], 1e-9)
    return axis, strength


def links(xyz, pairs, axis, strength):
    """Return one decision per candidate. Input axes are unit normals without signs."""
    a, b = pairs.T
    delta = xyz[b] - xyz[a]
    cosine = np.einsum("ij,ij->i", axis[a], axis[b])
    mid = axis[a] + np.where(cosine[:, None] < 0, -axis[b], axis[b])
    travel = np.abs(np.einsum("ij,ij->i", mid, delta))
    return (
        inside(delta)
        & (np.minimum(strength[a], strength[b]) >= 0.28)
        & (np.abs(cosine) >= np.cos(np.deg2rad(50)))
        & (travel <= 3 * np.linalg.norm(mid, axis=1))
    )


def cutouts(xyz, volume, workers=6):
    """Read only touched 128³ blocks, once each. Missing or truncated CT is an error."""
    url = S3 + volume
    response = session().get(url + ".zarray", timeout=30)
    response.raise_for_status()
    spec = response.json()
    if any(
        spec[k] != v
        for k, v in {
            "chunks": [128] * 3,
            "dtype": "|u1",
            "compressor": None,
            "filters": None,
            "order": "C",
            "dimension_separator": "/",
            "zarr_format": 2,
        }.items()
    ):
        raise ValueError("expected raw C-order 128³ uint8 CT blocks")
    centres = np.rint(xyz[:, ::-1])
    if not np.all((centres >= 9) & (centres + 9 < spec["shape"])):
        raise ValueError("cutout crosses volume boundary")
    start = centres.astype(np.int32) - 9
    tasks = defaultdict(list)
    for i, corner in enumerate(start):
        for key in itertools.product(
            *(range(x // 128, (x + 18) // 128 + 1) for x in corner)
        ):
            tasks[key].append(i)
    cubes = np.empty((len(xyz), 19, 19, 19), dtype="u1")

    def read(key):
        with session().get(url + "/".join(map(str, key)), timeout=(10, 60)) as resp:
            resp.raise_for_status()
            block = np.frombuffer(resp.content, "u1").reshape(128, 128, 128)
        origin = np.asarray(key) * 128
        for idx in tasks[key]:
            a = start[idx]
            lo, hi = np.maximum(a, origin), np.minimum(a + 19, origin + 128)
            cubes[idx][tuple(map(slice, lo - a, hi - a))] = block[
                tuple(map(slice, lo - origin, hi - origin))
            ]

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(read, tasks))
    return cubes


def features(xyz, dest, volume=None, checksum=None):
    """Cache cutouts only when the complete coordinate list and scan agree."""
    if volume is None:
        volume = json.loads(PLAN.read_text())["ct"]
    if dest.exists():
        with np.load(dest) as data:
            if data["volume"].item() != volume or not np.array_equal(data["xyz"], xyz):
                raise ValueError(f"cutout inputs changed: {dest}")
            cubes = data["ct"]
    else:
        cubes = cutouts(xyz, volume)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part.npz")
        np.savez(tmp, xyz=xyz, volume=volume, ct=cubes)
        tmp.replace(dest)
    if checksum and hashlib.sha256(cubes).hexdigest() != checksum:
        raise ValueError(f"unexpected CT values: {dest}")
    return normals(cubes)
