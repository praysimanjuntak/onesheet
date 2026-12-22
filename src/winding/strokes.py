"""Build local same-winding proposals from continuous, supervised Paris4 ink."""

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import tifffile
import zarr
from scipy import ndimage

import frontier
from bridge import HOME, features, links
from sources import S3, digest, fetch

PROTOCOL = Path(__file__).with_name("strokes_protocol.json")
PLAN = json.loads(PROTOCOL.read_text())
NEIGHBORS = tuple(itertools.product((-1, 0, 1), repeat=2))


def acquire():
    files = {}
    for segment in PLAN["segments"]:
        folder = HOME / segment
        key = "PHercParis4/" + segment
        pins = frontier.PLAN["segments"][key]
        base = frontier.PLAN["hf"] + key + "/"
        report = fetch(
            base + "report.json", folder / "report.json", pins["report.json"]
        )
        info = json.loads(report.read_text())
        if (info["F"], info["level"], info["label_um"]) != (20, 2, 2.4):
            raise ValueError("unexpected Paris4 grid")
        paths = [report]
        for keyfile in ("qc_ok.tif", "qc_switched.tif"):
            fetch(base + keyfile, frontier.HOME / key / keyfile, pins[keyfile])
        surface = info["mesh"].removesuffix(".tifxyz") + "_phasesnap.tifxyz/"
        for name in ("x.tif", "y.tif", "z.tif"):
            paths.append(fetch(base + surface + name, folder / name))
        for channel in ("inklabels", "supervision"):
            for tail in ("zarr.json", "c/0/0"):
                path = channel + ".zarr/2/" + tail
                paths.append(fetch(S3 + info["label_prefix"] + path, folder / path))
        files[segment] = {str(p.relative_to(folder)): digest(p) for p in paths}
    fingerprint = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    if fingerprint != PLAN["files_sha256_chain"]:
        raise ValueError("Paris4 inputs changed")


def trace(mask):
    """Double breadth-first sweep. Every intervening vertex must be accepted ink."""

    def sweep(root):
        parent = {root: None}
        queue = [root]
        for point in queue:
            i, j = point
            for di, dj in NEIGHBORS:
                q = i + di, j + dj
                if q not in parent and padded[q]:
                    parent[q] = point
                    queue.append(q)
        return queue[-1], parent

    padded = np.pad(mask, 1)
    first, _ = sweep(tuple(map(int, np.argwhere(padded)[0])))
    last, parent = sweep(first)
    route = []
    while last is not None:
        route.append(last)
        last = parent[last]
    return np.array(route) - 1


def proposals(segment):
    folder = HOME / segment
    qc = frontier.HOME / "PHercParis4" / segment
    mask = tifffile.imread(qc / "qc_ok.tif") == 1
    mask &= tifffile.imread(qc / "qc_switched.tif") == 0
    for name in ("inklabels", "supervision"):
        canvas = zarr.open_array(folder / (name + ".zarr/2"), mode="r")
        if canvas.shape != tuple(5 * n for n in mask.shape):
            raise ValueError("expected one level-2 node per five pixels")
        mask &= canvas[::5, ::5] > 0
    grid = [tifffile.memmap(folder / (k + ".tif"), mode="r") for k in "xyz"]
    for a in grid:
        mask &= (a > 0) & np.isfinite(a)
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())
    paths = []
    for idx, box in enumerate(ndimage.find_objects(labels), 1):
        if sizes[idx] < 25:
            continue
        ij = trace(labels[box] == idx) + [s.start for s in box]
        xyz = np.stack([a[tuple(ij.T)] for a in grid], 1) / 4
        keep = [0]
        for i, point in enumerate(xyz[1:], 1):
            if np.linalg.norm(point - xyz[keep[-1]]) >= 17:
                keep.append(i)
        if len(keep) >= 4:
            paths.append((f"{segment}-{idx}", xyz[keep]))
    return sorted(paths, key=lambda row: -length(row[1]))[:30]


def length(xyz):
    return float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum())


def collections(paths):
    """VC3D v1 same-winding strips. Point IDs are unique across the document."""
    number = 0
    for i, (name, xyz) in enumerate(paths, 1):
        yield (
            str(i),
            {
                "name": name,
                "color": [0.1, 0.7, 0.65],
                "metadata": {"winding_is_absolute": False},
                "points": {
                    str(k): {"p": point.tolist(), "wind_a": None, "creation_time": 0}
                    for k, point in enumerate(xyz, number)
                },
            },
        )
        number += len(xyz)


def document(paths):
    return {
        "vc_pointcollections_json_version": "1",
        "collections": dict(collections(paths)),
    }


def cut(paths, allowed):
    selected = []
    start = 0
    for name, xyz in paths:
        n = len(xyz) - 1
        breaks = np.flatnonzero(~allowed[start : start + n]) + 1
        for j, fragment in enumerate(np.split(xyz, breaks)):
            if len(fragment) >= 4:
                selected.append((f"{name}-{j}", fragment))
        start += n
    if start != len(allowed):
        raise ValueError("expected one decision per edge")
    return selected


def main():
    acquire()
    paths = [row for segment in PLAN["segments"] for row in proposals(segment)]
    xyz = np.vstack([p for _, p in paths])
    ends = np.cumsum([len(p) for _, p in paths]) - 1
    first = np.delete(np.arange(len(xyz)), ends)
    pairs = np.column_stack((first, first + 1))
    print(f"{len(paths)} candidate paths, {len(xyz)} vertices", flush=True)
    axis, strength = features(xyz, HOME / "strokes.npz")
    keep = links(xyz, pairs, axis, strength)
    filtered = cut(paths, keep)
    np.savez(
        HOME / "paths.npz",
        xyz=xyz,
        ends=ends,
        pairs=pairs,
        keep=keep,
        names=[name for name, _ in paths],
    )
    out = HOME / "onesheet_strokes.json"
    out.write_text(
        json.dumps(document(filtered), separators=(",", ":"), allow_nan=False) + "\n"
    )
    print(
        len(filtered),
        "strips;",
        sum(len(p) for _, p in filtered),
        "points;",
        digest(out),
    )


if __name__ == "__main__":
    main()
