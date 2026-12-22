"""Select transfer strips using only public reference masks, before inference."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import zarr
from PIL import Image

from blocks import interpolate
from sources import ROOT, S3, SRC, chunk, digest, fetch, fetch_mesh, mesh, mesh_url

CASES = {
    "0841": (
        "20260220213127-w00",
        "20260220214732-auto_grown_20260220144552896",
        "20260221022814-auto_grown_20260220174252405",
    ),
    "1447": ("w058", "w060"),
    "0343P": ("20250511003658-tifxyz",),
}
HF1447 = "https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/resolve/7e4d918712a8d8642a6fdeee45b80217c1e98317/"
IR = "https://raw.githubusercontent.com/DomRusso2/ir-truth-9um/7e96b969d3a1407504db4826543136573bda78b8/data/"


def get_control(obj, name):
    base = SRC / name
    url = HF1447 + name + "/tifxyz/" if obj == "1447" else mesh_url(obj, name)
    fetch_mesh(url, base)
    xyz = mesh(base)
    step = round(1 / json.loads((base / "meta.json").read_text())["scale"][0])
    shape = tuple(step * s for s in xyz.shape[:2])

    def png(url):
        with Image.open(fetch(url, base / Path(url).name)) as im:
            return np.asarray(im.convert("L"))

    if obj == "0841":
        labels = f"{S3}PHerc0841/segments/{name}/ink-labels/2.403um-volume-20260319124803/20260918/"

        def project(key):
            prefix = key + ".zarr/0/"
            for suffix in ("zarr.json", "c/0/0"):
                fetch(labels + prefix + suffix, base / prefix / suffix)
            source = zarr.open_array(base / prefix, mode="r")
            # Thomas–Chicoineau half-cell transform on the 20-voxel grid.
            indices = [
                np.clip(np.rint((np.arange(n) + 10.5) * f / n - 10.5), 0, f - 1).astype(
                    int
                )
                for f, n in zip(source.shape, shape, strict=True)
            ]
            return source.oindex[tuple(indices)] != 0

        supervised = project("supervision") & project("validation")
        ink = project("inklabels") & supervised
    elif obj == "1447":
        labels = HF1447 + name + "/labels/"
        supervised = png(labels + "mask.png") != 0
        ink = (png(labels + "inklabels.png") > 127) & supervised
    else:
        labels = IR
        ink = png(labels + "truth_ink.png") > 0
        supervised = ink | (png(labels + "truth_noink.png") > 0)
    if ink.shape != shape or not ink.any():
        raise ValueError((name, ink.shape, shape))
    return (
        xyz,
        step,
        supervised,
        ink,
        {
            "scroll": obj,
            "segment": name,
            "mesh": url,
            "labels": labels,
            "hashes": {
                str(p.relative_to(base)): digest(p)
                for p in sorted(base.rglob("*"))
                if p.is_file()
            },
        },
    )


def strip(xyz, step, supervised, ink, obj):
    # Max ink mass on a fixed 64-pixel grid, 384 x 640 px, never model scores.
    h, w = 384, 640
    ny, nx = np.array(ink.shape) // 64
    bins = ink[: ny * 64, : nx * 64].reshape(ny, 64, nx, 64).sum((1, 3))
    density = np.lib.stride_tricks.sliding_window_view(bins, (h // 64, w // 64)).sum(
        (-1, -2)
    )
    top, left = np.array(np.unravel_index(density.argmax(), density.shape)) * 64
    rc = np.indices((h, w), dtype="f4").reshape(2, -1).T
    pos = rc.astype(int) + [top, left]
    labels = np.where(supervised[tuple(pos.T)], ink[tuple(pos.T)].astype("i1"), -1)
    # Youssef's 4-voxel grid has vertex (i,j) at pixel (4i,4j).
    q = (pos + (0 if obj == "1447" else 0.5)) / step
    ij = q.astype(int)
    inside = (ij < np.array(xyz.shape[:2]) - 1).all(1)
    y, x = ij[inside].T
    quad = np.stack(
        [xyz[y, x], xyz[y, x + 1], xyz[y + 1, x], xyz[y + 1, x + 1]], axis=1
    )
    material = (quad > 0).all((1, 2))
    sel = np.flatnonzero(inside)[material]
    centres, normals, _ = interpolate(quad[material], (q[sel] - ij[sel]).astype("f4"))
    return {
        "xyz": centres,
        "normal": normals,
        "label": labels[sel],
        "pixel": sel,
        "shape": [h, w],
        "origin": [top, left],
        "full_counts": np.bincount(labels + 1, minlength=3),
    }


def main():
    out = ROOT / "controls"
    out.mkdir(exist_ok=True)
    metadata = []
    jobs = {}
    with ThreadPoolExecutor(5) as pool:
        for obj, names in CASES.items():
            for name in names:
                xyz, step, supervised, ink, provenance = get_control(obj, name)
                data = strip(xyz, step, supervised, ink, obj)
                del xyz, supervised, ink
                np.savez(out / (name + ".npz"), **data)
                keys = np.unique(data["xyz"][:, ::-1].astype(int) // 128, axis=0)
                for key in keys:
                    k = obj, tuple(key)
                    if k not in jobs:
                        jobs[k] = pool.submit(chunk, *k)
                provenance.update(
                    n_chunks=len(keys),
                    origin=list(map(int, data["origin"])),
                    counts=np.bincount(data["label"] + 1, minlength=3).tolist(),
                )
                metadata.append(provenance)
                print(
                    name,
                    len(keys),
                    provenance["origin"],
                    provenance["counts"],
                    flush=True,
                )
        for job in jobs.values():
            job.result()
    (out / "index.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
