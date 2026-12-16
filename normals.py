"""Optional sidecar for the immutable OneSheet v0.4 PHerc0009B trial."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from bundle import archive
from sources import EXCLUDE, ROOT, digest

TRIAL = ROOT / "duet/9b"
SHA = {
    "soft": "a4244aa8ba7b56dc446d3c78d252e1e0ef2c43c8a099e29016a14e8ea1c3a81f",
    "uniform": "0dd2fae016259a98c2724defb1d7f3a1eee13632ebe05301e8ec1b0eb698f72d",
}


def match(source, points):
    """Exact global float32 coordinates within the original site, segment and class."""

    def key(p):
        return np.ascontiguousarray(p, dtype="f4").view("V12").ravel()

    a, b = key(source), key(points)
    order = a.argsort()
    keys = a[order]
    if np.any(keys[1:] == keys[:-1]):
        raise ValueError("duplicate source point")
    i = np.searchsorted(keys, b)
    if (i == len(a)).any() or not np.array_equal(keys[i], b):
        raise ValueError("point is not in the specified site, segment and class")
    return order[i]


def attach(table, sites, folder):
    pts = table["points_zyx"].combine_chunks()
    offsets = pts.offsets.to_numpy()
    p = pts.values.values.to_numpy().reshape(-1, 3)
    normals = np.empty_like(p)
    labels = np.empty(len(p), "u1")
    origins = np.empty_like(p, dtype="i4")
    point_ids = np.empty(len(p), "i4")
    groups = table["scribble_id"].to_pylist()
    loaded = None
    for j, name in enumerate(groups):
        site, sid, label = name.split(":")
        spec = sites[site]
        if (
            sid == EXCLUDE
            or label != table["label"][j].as_py()
            or label not in ("ink", "no_ink")
        ):
            raise ValueError(name)
        if site != loaded:
            with np.load(folder / f"{site}.npz") as sample:
                origin = np.array(spec["index"], "i4") * 128
                source = sample["xyz"][:, ::-1] + origin.astype("f4")
                normal = sample["normal"][:, ::-1]
                seg, ink = sample["segment"], sample["y"]
            loaded = site
        candidates = np.flatnonzero(
            (seg == spec["segments"].index(sid)) & (ink == (label == "ink"))
        )
        sl = slice(offsets[j], offsets[j + 1])
        idx = candidates[match(source[candidates], p[sl])]
        normals[sl], origins[sl], labels[sl], point_ids[sl] = (
            normal[idx],
            origin,
            ink[idx],
            idx,
        )
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-5)
    voxel = np.rint(p).astype("i4")
    local = voxel - origins
    if (
        (local < 0).any()
        or (local >= 128).any()
        or len(np.unique(voxel, axis=0)) != len(p)
    ):
        raise ValueError("voxel collision or move outside original cube")
    values = pa.FixedSizeListArray.from_arrays(pa.array(normals.ravel()), 3)
    result = table.append_column(
        "normals_zyx", pa.ListArray.from_arrays(pts.offsets, values)
    )
    arrays = {
        "points_zyx": p,
        "normals_zyx": normals,
        "ink": labels,
        "offsets": offsets,
        "scribble_id": np.asarray(groups),
        "origin_zyx": origins,
        "voxel_zyx": local.astype("u1"),
        "point_id": point_ids,
    }
    return result, arrays


def build(trial, data, output):
    records = json.loads((data / "provenance.json").read_text())["sites"]
    sites = {
        r["site"]: r
        for r in records
        if r["split"] == "train" and r["scroll"] == "0009B"
    }
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp)
        for arm, expected in SHA.items():
            path = trial / f"{arm}.parquet"
            if digest(path) != expected:
                raise ValueError(f"expected the original v0.4 {arm} file")
            table = pq.read_table(path)
            result, arrays = attach(table, sites, data / "train/samples")
            pq.write_table(result, dest / path.name, compression="zstd")
            np.savez_compressed(dest / f"{arm}.npz", **arrays)
            name = arm + ".json"
            (dest / name).write_bytes((trial / name).read_bytes())
            print(arm, len(result), len(arrays["ink"]), int(arrays["ink"].sum()), "ink")
        intro = (
            Path("README.md")
            .read_text()
            .split("### Per-point normals", 1)[1]
            .split("\n## ", 1)[0]
        )
        (dest / "README.md").write_text("# Per-point normals" + intro)
        paths = [*sorted(dest.iterdir()), Path("LICENSE")]
        sums = dest / "SHA256SUMS"
        sums.write_text("".join(f"{digest(p)}  {p.name}\n" for p in paths))
        archive(
            output, [(p, Path("onesheet-9b-normals") / p.name) for p in [*paths, sums]]
        )
    output.with_suffix(".zip.sha256").write_text(f"{digest(output)}  {output.name}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, default=TRIAL)
    parser.add_argument("--data", type=Path, default=ROOT / "release")
    parser.add_argument(
        "--out", type=Path, default=ROOT / "duet/onesheet-9b-normals.zip"
    )
    args = parser.parse_args()
    build(args.trial, args.data, args.out)
