"""Inspect native CT between reference locations without reading any ink score."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d

from ct_boxes import acquire, region
from duet import HOME, PACK, PLAN, SCROLLS, TEST, endpoints
from pack import write_json
from pairs import profile
from sources import SRC, digest, fetch, volume


def frame(a, b):
    v = b - a
    direction = v / np.linalg.norm(v, axis=1, keepdims=True)
    u = np.cross(direction, np.eye(3, dtype="f4")[np.argmin(abs(direction), axis=1)])
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    return direction, u, np.cross(direction, u)


def resolved(ray, d):
    """An absolute CT contrast floor and a single descent between two local maxima."""
    y = gaussian_filter1d(ray.astype("f4"), 1.4, axis=1)
    index = np.arange(y.shape[1])[None]
    # The transect starts 4 voxels before A and ends 4 after B.
    pad = 9 * (y.shape[1] - 1) / (d[:, None] + 8)
    left = np.argmax(np.where(index <= pad, y, -1), axis=1)
    right = np.argmax(np.where(index >= y.shape[1] - 1 - pad, y, -1), axis=1)
    i = np.arange(len(y))
    lower_peak = np.minimum(y[i, left], y[i, right])
    between = (index >= left[:, None]) & (index <= right[:, None])
    valley = np.min(np.where(between, y, 256), axis=1)
    high = y > ((lower_peak + valley) / 2)[:, None]
    drops = (high[:, :-1] & ~high[:, 1:] & between[:, 1:]).sum(1)
    return (
        (lower_peak >= 85) & (valley <= 80) & (lower_peak - valley >= 40) & (drops == 1)
    )


def capture(obj, table):
    xyz = endpoints(table)
    midpoint = xyz.mean(1)
    _, inverse = np.unique(midpoint.astype(int) // 128, axis=0, return_inverse=True)
    order = np.argsort(inverse)
    groups = np.split(order, np.cumsum(np.bincount(inverse))[:-1])
    boxes = []
    for ids in groups:
        p = xyz[ids, :, ::-1]
        boxes.append(
            (
                np.floor(p.min((0, 1))).astype(int) - 30,
                np.ceil(p.max((0, 1))).astype(int) + 31,
            )
        )
    url = volume(obj) + "/0/"
    meta = json.loads(fetch(url + ".zarray", HOME / f"{obj}-ct.json").read_text())
    if (
        meta["chunks"] != [128] * 3
        or meta["compressor"] is not None
        or meta["dtype"] != "|u1"
    ):
        raise ValueError("unexpected native CT storage")
    write_json(PACK / f"{obj}-ct.json", acquire(obj, boxes))
    votes = np.zeros(len(table), "u1")
    for ids, box in zip(groups, boxes, strict=True):
        a, b = (xyz[ids] - box[0][::-1].astype("f4")).transpose(1, 0, 2)
        ct = region(obj, box)
        n, u, v = frame(a, b)
        d = np.linalg.norm(b - a, axis=1)
        for shift in (0, 3 * u, -3 * u, 3 * v, -3 * v):
            rays = profile(ct, a - 4 * n + shift, b - a + 8 * n, np.linspace(0, 1, 65))
            votes[ids] += resolved(rays, d)
    print(obj, "votes", np.bincount(votes), flush=True)
    # CT extraction and the blinded sample use 128 cells. Inference errors
    # cluster over larger areas: resample the prespecified 256-voxel blocks.
    _, block = np.unique(midpoint.astype(int) // 256, axis=0, return_inverse=True)
    return (
        table.append_column("gap_votes", pa.array(votes))
        .append_column("review_cell", pa.array(inverse.astype("i4")))
        .append_column("block", pa.array(block.astype("i4")))
    )


def crop(obj, points):
    lo = np.floor(points.min(0)[::-1]).astype(int) - 30
    hi = np.ceil(points.max(0)[::-1]).astype(int) + 31
    data = region(obj, (lo, hi))
    a, b = points - lo[::-1].astype("f4")
    n, u, _ = frame(a[None], b[None])
    start = a + np.arange(-22, 23, dtype="f4")[:, None] * u - 12 * n
    end = start + b - a + 24 * n
    plane = profile(data, start, end - start, np.linspace(0, 1, 100))
    image = (
        Image.fromarray(np.clip(plane * 1.45, 0, 255).astype("u1"))
        .resize((200, 90))
        .convert("RGB")
    )
    draw = ImageDraw.Draw(image)
    for x in (12, 12 + np.linalg.norm(a - b)):
        col = int(200 * x / (24 + np.linalg.norm(a - b)))
        for y in (4, 66):
            draw.line((col, y, col, y + 19), fill="#ffd845", width=2)
    return image


def review(tables):
    rng = np.random.default_rng(PLAN["review_seed"])
    chosen = []
    for obj, table in tables.items():
        used = set()
        votes = table["gap_votes"].to_numpy()
        block = table["review_cell"].to_numpy()
        for grade in (True, False):
            ids = rng.permutation(np.flatnonzero((votes >= 4) == grade))
            count = 0
            for i in ids:
                if block[i] in used:
                    continue
                used.add(block[i])
                chosen.append((obj, int(i)))
                count += 1
                if count == 16:
                    break
    rng.shuffle(chosen)
    page = Image.new("RGB", (8 * 206, ((len(chosen) + 7) // 8) * 115), "#111920")
    draw = ImageDraw.Draw(page)
    xyz = {k: endpoints(t) for k, t in tables.items()}
    for num, (obj, i) in enumerate(chosen):
        x, y = (num % 8) * 206, (num // 8) * 115
        draw.text((x + 2, y), str(num + 1), font_size=16, fill="white")
        page.paste(crop(obj, xyz[obj][i]), (x, y + 20))
    page.save("results/duet-review.png")
    write_json(PACK / "review-key.json", chosen)


def save_queries(obj, table):
    normals = np.stack(
        [
            np.column_stack([table[f"{side}_n{axis}"].to_numpy() for axis in "zyx"])
            for side in "ab"
        ],
        axis=1,
    )
    np.savez_compressed(
        PACK / f"{obj}-queries.npz",
        zyx=endpoints(table)[:, :, ::-1],
        normal_zyx=normals,
    )


def main():
    PACK.mkdir(exist_ok=True)
    cases = json.loads((TEST / "cases.json").read_text())
    sources = {}
    for case in cases:
        if case["scroll"] not in SCROLLS:
            continue
        sid = case["sid"]
        sources[sid] = {
            k: case[k]
            for k in ("segment", "scroll", "labels", "source", "origin", "shape")
        }
        sources[sid]["labels_sha256"] = digest(TEST / f"{sid}-labels.npy")
        sources[sid]["render_sha256"] = digest(TEST / f"{sid}.npy")
        sources[sid]["mesh_sha256"] = {
            k: digest(SRC / case["segment"] / k) for k in ("x.tif", "y.tif", "z.tif")
        }
    write_json(PACK / "surfaces.json", sources)
    tables = {}
    for obj in SCROLLS:
        tables[obj] = capture(obj, pq.read_table(HOME / f"{obj}-geometry.parquet"))
        pq.write_table(tables[obj], PACK / f"{obj}.parquet", compression="zstd")
        save_queries(obj, tables[obj])
    review(tables)


if __name__ == "__main__":
    main()
