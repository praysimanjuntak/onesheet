"""Gather just the Lasagna normals or sheet density a mesh touches, at level-2 positions."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from bridge import HOME
from sources import fetch, session

PLAN = Path(__file__).with_name("slip_protocol.json")
BRICK = 32**3
HELD = PLAN.with_name("held_protocol.json")
# Level-4 grid and cache folder, then per field: the protocol naming its source, the key
# of its table hash there, bricks and channels.
SCANS = {
    "PHercParis4": (
        (4737, 2044, 2044),
        HOME,
        {
            "orientation": (PLAN, "table_sha256", 155870, 2),
            "density": (
                PLAN.with_name("step_protocol.json"),
                "density_table_sha256",
                155810,
                1,
            ),
        },
    ),
    "PHerc0332": (
        (2100, 986, 986),
        HOME / "0332",
        {
            "orientation": (HELD, "table_sha256", 16883, 2),
            "density": (HELD, "table_sha256", 16883, 1),
        },
    ),
}


def decode(raw):
    xy = (raw.astype("f4") - 128) / 127
    z = np.sqrt(np.maximum(1 - (xy * xy).sum(-1), 0))
    normal = np.concatenate((xy, z[..., None]), -1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    normal[(raw == 0).all(-1)] = np.nan
    return normal


def read_field(indices, kind, scan):
    """Group consecutive and nearby brick rows, never fetching a whole channel."""
    _, folder, sources = SCANS[scan]
    plan, sha, bricks, channels = sources[kind]
    cfg = json.loads(plan.read_text())
    base = cfg[kind]
    table = np.load(fetch(base + "table.npy", folder / kind / "table.npy", cfg[sha]))
    row = table[tuple((indices // 32).T)]
    loc = np.ravel_multi_index((indices % 32).T, (32,) * 3)
    order = np.argsort(row)
    rows = row[order]
    starts = np.flatnonzero(
        np.r_[True, (np.diff(rows) > 12) | (np.diff(rows // 128) != 0)]
    )
    samples = np.zeros((len(indices), channels), "u1")

    def gather(bounds):
        lo, hi, channel = bounds
        sel = order[lo:hi]
        offset = int(rows[lo]) * BRICK
        end = (int(rows[hi - 1]) + 1) * BRICK - 1
        if not end // BRICK:
            return
        key = f"{offset}-{end}"
        with session().get(
            base + f"channel_{channel}.u8",
            headers={"Range": "bytes=" + key},
            timeout=(10, 90),
            stream=True,
        ) as r:
            r.raise_for_status()
            if (
                r.status_code != 206
                or r.headers.get("Content-Range") != f"bytes {key}/{bricks * BRICK}"
            ):
                raise ValueError(
                    f"unexpected byte range: {r.headers.get('Content-Range')}"
                )
            payload = np.frombuffer(r.content, "u1")
            if len(payload) != end + 1 - offset:
                raise ValueError("truncated Lasagna range")
            samples[sel, channel] = payload[(row[sel] - rows[lo]) * BRICK + loc[sel]]

    jobs = [
        (lo, hi, c)
        for lo, hi in zip(starts, np.r_[starts[1:], len(rows)])
        for c in range(channels)
    ]
    print(f"{len(indices):,} vertices, {len(jobs):,} byte ranges", flush=True)
    with ThreadPoolExecutor(6) as pool:
        for n, _ in enumerate(pool.map(gather, jobs), 1):
            if not n % 1000:
                print(n, "ranges", flush=True)
    return samples


def density(grids, scan="PHercParis4"):
    """Sheets per level-2 voxel at every valid vertex, NaN where Lasagna has none."""
    raw = field(grids, "density", scan)[:, 0].astype("f4")
    return np.where(raw > 0, raw / 1000, np.nan)


def lasagna(grids, scan="PHercParis4"):
    """Yield each mesh with its normals and sheet density as grids, NaN where unknown."""
    raw, sheets, start = field(grids, scan=scan), density(grids, scan), 0
    for name, points in grids.items():
        known = np.isfinite(points).all(2)
        stop = start + np.count_nonzero(known)
        normals = np.full(points.shape, np.nan, "f4")
        normals[known] = decode(raw[start:stop])
        rho = np.full(known.shape, np.nan, "f4")
        rho[known] = sheets[start:stop]
        yield name, points, normals, rho
        start = stop


def field(grids, kind="orientation", scan="PHercParis4"):
    shape, folder, _ = SCANS[scan]
    points = [a[np.isfinite(a).all(2)] for a in grids.values()]
    ijk = np.rint(np.vstack(points)[:, ::-1] / 4).astype(np.int32)
    if not np.all((ijk >= 0) & (ijk < shape)):
        raise ValueError(f"expected {scan} XYZ coordinates at level 2")
    cache = folder / kind / (hashlib.sha256(ijk).hexdigest() + ".npy")
    if not cache.exists():
        raw = read_field(ijk, kind, scan)
        tmp = cache.with_suffix(".part.npy")
        np.save(tmp, raw)
        tmp.replace(cache)
    return np.load(cache).reshape(len(ijk), -1)
