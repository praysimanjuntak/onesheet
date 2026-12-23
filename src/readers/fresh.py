"""Prepare two new transfer scrolls without using reader scores to choose inputs."""

import csv
import itertools
import json
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
import zarr
from PIL import Image
from requests import HTTPError
from scipy.ndimage import map_coordinates

from blocks import interpolate
from core_data import HOME
from sources import S3, digest, fetch, fetch_mesh, mesh
from v3_data import domain

URL = "https://huggingface.co/datasets/vincentl065/herculaneum-ink-labels/resolve/e5db4e3708dcc9d2377953e48ec13173981775a6/"
DEST = HOME / "fresh"


def pull306(base, folder, supervised, workers):
    lo, hi, _ = domain(supervised)
    store = folder / "layers.zarr"
    suffixes = [".zarray"] + [
        f"0.{y}.{x}"
        for y in range(lo[0] // 256, (hi[0] + 255) // 256)
        for x in range(lo[1] // 256, (hi[1] + 255) // 256)
    ]
    list(workers.map(lambda k: fetch(base + "layers.zarr/" + k, store / k), suffixes))
    layers = zarr.open_array(store, mode="r")
    if layers.shape != (21, *supervised.shape) or layers.chunks != (21, 256, 256):
        raise ValueError(base)
    return layers[2:19, lo[0] : hi[0], lo[1] : hi[1]]


@cache
def chunk(url, index):
    key = "/".join(map(str, index[::-1]))
    try:
        path = fetch(url + key, HOME / "ct" / key.replace("/", "_"))
    except HTTPError as error:
        # Public masked Zarr has physically absent chunks at its outer edge.
        if error.response.status_code != 404:
            raise
        return None
    if path.stat().st_size != 128**3:
        raise ValueError(key)
    return path


def load_region(url, a, b):
    # Only materialize the support of this interpolation box, not a CT scan.
    sub = np.empty(tuple((b - a)[::-1]), "u1")
    for ijk in itertools.product(
        *(range(i // 128, (j + 127) // 128) for i, j in zip(a, b, strict=True))
    ):
        start = np.array(ijk) * 128
        lo, hi = np.maximum(start, a), np.minimum(start + 128, b)
        src = tuple(
            slice(i, j)
            for i, j in zip((lo - start)[::-1], (hi - start)[::-1], strict=True)
        )
        dst = tuple(
            slice(i, j) for i, j in zip((lo - a)[::-1], (hi - a)[::-1], strict=True)
        )
        path = chunk(url, ijk)
        if path is None:
            sub[dst] = 0
        else:
            data = np.memmap(path, mode="r", dtype="u1", shape=(128,) * 3)
            sub[dst] = data[src]
    return sub


def picture_uv(rows, cols, meta, *, align=True):
    """In the released points the first AND last full-grid pixels hit nodes."""
    height, width = meta["picture_frame"]["grid_full_hw"]
    top, left = meta["picture_frame"]["offset_yx"]
    uv = np.column_stack((height - 1 - (rows + top), cols + left))
    if not align:
        return uv / 4
    return uv * np.array(
        [(height // 4 - 1) / (height - 1), (width // 4 - 1) / (width - 1)]
    )


def sample_mesh(grid, uv):
    r, c = np.floor(uv).astype(int).T
    nodes = np.stack(
        [grid[r, c], grid[r, c + 1], grid[r + 1, c], grid[r + 1, c + 1]], 1
    )
    ok = (nodes > 0).all((1, 2))
    pos, n, _ = interpolate(nodes[ok], uv[ok] % 1)
    return ok, pos, n


def check_xyz(base, folder, meta, labels, grid):
    """Choose the coordinate convention by physical positions, never reader scores."""
    src = fetch(
        base + "labels_3d/points.npz",
        folder / "points.npz",
        "3c3f08773bdf7267109a6f78b96a605ec791ca7604390d8594fd24ffcabcb51d",
    )
    with np.load(src) as data:
        y, x = data["picture_yx"].astype(int).T
        xyz = data["zyx"][:, ::-1]
        truth = data["label"]
    if len(y) != meta["labels_3d"]["n_points"] or not np.array_equal(
        labels[y, x], truth + 1
    ):
        raise ValueError("published z11 point labels do not match image")
    report = {"source": base, "points": len(y)}
    for align in (False, True):
        errors = []
        missed = 0
        for k in range(0, len(y), 150000):
            sl = slice(k, k + 150000)
            uv = picture_uv(y[sl], x[sl], meta, align=align)
            ok, pos, _ = sample_mesh(grid, uv)
            missed += int(truth[sl][~ok].sum())
            errors.append(np.linalg.norm(pos - xyz[sl][ok], axis=1))
        d = np.concatenate(errors)
        report["align_endpoints" if align else "grid_step"] = {
            "complete": len(d),
            "omitted_ink": missed,
            "median_vox": float(np.median(d)),
            "p95_vox": float(np.quantile(d, 0.95)),
            "max_vox": float(d.max()),
        }
    if report["align_endpoints"]["max_vox"] > 0.001:
        raise ValueError("unexpected z11 pixel geometry")
    Path("results/z11.json").write_text(json.dumps(report, indent=2) + "\n")
    return report["align_endpoints"]["complete"]


def render846(base, folder, meta, labels, workers, reach=8):
    fetch_mesh(base + "surface.tifxyz/", folder / "surface")
    grid = mesh(folder / "surface")
    if digest(folder / "surface/x.tif") != meta["surface"]["mesh_x_tif_sha256"]:
        raise ValueError("unexpected 0846B mesh")
    height, width = meta["picture_frame"]["grid_full_hw"]
    if grid.shape[:2] != (height // 4, width // 4):
        raise ValueError("unexpected surface resolution")
    n_valid = check_xyz(base, folder, meta, labels, grid)
    url = S3 + meta["volume"] + "/0/"
    zinfo = json.loads(fetch(url + ".zarray", folder / "ct.json").read_text())
    if (
        zinfo["chunks"] != [128] * 3
        or zinfo["dtype"] != "|u1"
        or zinfo["compressor"] is not None
        or zinfo["fill_value"] != 0
    ):
        raise ValueError(zinfo)
    valid_nodes = grid[(grid > 0).all(2)]
    boxes = np.unique(
        np.concatenate(
            [
                ((valid_nodes + off) // 128).astype("i4")
                for off in itertools.product((-reach - 5, reach + 5), repeat=3)
            ]
        ),
        axis=0,
    )
    list(workers.map(lambda q: chunk(url, tuple(q)), boxes))
    out = np.zeros((2 * reach + 1, *labels.shape), "u1")
    # Compute cross(column tangent, row tangent) in the ORIGINAL mesh frame.
    # This mesh's normals point inward; the display reverses rows *only*.
    for y in range(0, len(labels), 96):
        for x in range(0, labels.shape[1], 96):
            a, b = np.mgrid[
                y : min(y + 96, len(labels)), x : min(x + 96, labels.shape[1])
            ].reshape(2, -1)
            ok, pos, n = sample_mesh(grid, picture_uv(a, b, meta))
            labels[a[~ok], b[~ok]] = 0
            if not ok.any():
                continue
            lower = np.floor(pos.min(0)).astype(int) - reach - 1
            upper = np.ceil(pos.max(0)).astype(int) + reach + 2
            ct = load_region(url, lower, upper)
            steps = np.arange(-reach, reach + 1, dtype="f4")[:, None, None]
            pts = (pos - lower.astype("f4"))[None] + steps * n
            out[:, a[ok], b[ok]] = map_coordinates(
                ct, pts[..., ::-1].transpose(2, 0, 1), order=1
            )
    if np.count_nonzero(labels) != n_valid:
        raise ValueError("labeled point count differs from source geometry")
    lo, hi, _ = domain(labels != 0)
    return out[:, lo[0] : hi[0], lo[1] : hi[1]]


def prepare(row, workers):
    name = row["entry"]
    obj = row["scroll"][5:]
    folder = HOME / name
    base = URL + row["path"] + "/"
    prov = fetch(base + "provenance.json", folder / "provenance.json")
    meta = json.loads(prov.read_text())
    label_path = fetch(
        base + "labels/origin_label.png", folder / "labels/origin_label.png"
    )
    with Image.open(label_path) as im:
        raw = np.asarray(im)
    if list(raw.shape) != meta["size_hw"] or not np.isin(raw, [0, 1, 2, 255]).all():
        raise ValueError(name)
    labels = np.where(raw < 2, raw + 1, 0).astype("u1")
    if obj == "0306B":
        stack = pull306(base, folder, labels > 0, workers)
    else:
        stack = render846(base, folder, meta, labels, workers)
    lo, hi, tiles = domain(labels != 0)
    labels = labels[lo[0] : hi[0], lo[1] : hi[1]]
    if stack.shape != (17, *labels.shape) or stack.dtype != np.uint8:
        raise ValueError(stack.shape)
    np.save(DEST / f"{name}.npy", stack)
    np.save(DEST / f"{name}-labels.npy", labels)
    info = {
        "sid": name,
        "scroll": obj,
        "source": base,
        "label_sha256": digest(label_path),
        "meta_sha256": digest(prov),
        "origin": lo.tolist(),
        "shape": list(labels.shape),
        "tiles": tiles,
        "n": int(np.count_nonzero(labels)),
        "ink": int(np.count_nonzero(labels == 2)),
    }
    print(name, info["n"], info["ink"], stack.shape, len(tiles), flush=True)
    return info


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    with fetch(URL + "entries.csv", HOME / "entries.csv").open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["scroll"] in ("PHerc0306B", "PHerc0846B") and r["role"] == "reference"
        ]
    with ThreadPoolExecutor(10) as workers:
        cases = [prepare(r, workers) for r in rows]
    (DEST / "cases.json").write_text(json.dumps(cases, indent=1) + "\n")
    names = sorted([p for p in DEST.iterdir() if p.suffix in (".json", ".npy")])
    (DEST / "SHA256SUMS").write_text("".join(f"{digest(p)}  {p.name}\n" for p in names))


if __name__ == "__main__":
    main()
