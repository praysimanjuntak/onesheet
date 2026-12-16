"""Join the locked v0.4 sample to CT profiles and build paired native targets."""

import csv
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from depth_rays import HOME, RAYS, sample_path, sites
from pack import PACK, write_json
from sources import EXCLUDE, ROOT, SCANS, TRAIN, digest

SOFT = ROOT / "duet/soft"
INPUTS = {
    PACK
    / "SHA256SUMS": "2eeafc28e16d31ac484f65a3fbabc061bfb905469068181f568f813797acea3d",
    SOFT
    / "points.parquet": "de7e3233e97590aa7cab245bd90af551ffceba4763941847dabf61ddf0d34fbb",
    SOFT
    / "stos.parquet": "31f2f863cf3ba5a8a9fe920578e8fc1fa28f56d33c0521b4483834a153a36b75",
    SOFT
    / "train.json": "6d2bd9822d566cfe24469e5a26cfc423bbfb43b8f7f00d340131f7a772353fc0",
}
CENTER = 12
SHIFTS = np.arange(-4, 5)
PROFILES = HOME / "profiles"
TARGETS = HOME / "targets"


def verify_sources():
    for p, expected in INPUTS.items():
        if digest(p) != expected:
            raise ValueError(f"not the original v0.4 file: {p}")
    for line in (PACK / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if digest(PACK / name) != expected:
            raise ValueError(name)
    for site, expected in json.loads((RAYS / "hashes.json").read_text()).items():
        if digest(RAYS / (site + ".npy")) != expected:
            raise ValueError(site)


def confidence():
    """Map back to the original within-site point order, not Parquet group order."""
    t = pq.read_table(
        SOFT / "points.parquet",
        columns=["site", "point_id", "quarters", "sampled", "ink"],
    )
    keys = t["site"].combine_chunks().dictionary_encode()
    site = keys.indices.to_numpy()
    ids = t["point_id"].to_numpy()
    columns = [t[col].to_numpy() for col in ("quarters", "sampled", "ink")]
    order = np.lexsort((ids, site))
    counts = np.bincount(site)
    result = {}
    for name, idx in zip(
        keys.dictionary.to_pylist(), np.split(order, counts.cumsum()[:-1]), strict=True
    ):
        np.testing.assert_array_equal(ids[idx], np.arange(len(idx)))
        result[name] = tuple(col[idx] for col in columns)
    return result


def strata(segments, y, take):
    for seg in np.unique(segments[take]):
        mask = take & (segments == seg)
        pos, neg = mask & (y == 1), mask & (y == 0)
        if pos.sum() >= 16 and neg.sum() >= 16:
            yield pos, neg


def contrast(rays, segments, y, take):
    window = rays[:, CENTER - 4 : CENTER + 5]
    curves = [
        window[pos].mean(0) - window[neg].mean(0)
        for pos, neg in strata(segments, y, take)
    ]
    if curves:
        return np.mean(curves, axis=0) / 256
    return None


def select_shift(curve):
    value = curve - 0.05 * np.abs(SHIFTS)
    best = max(range(len(value)), key=lambda i: (value[i], -abs(SHIFTS[i])))
    return int(SHIFTS[best])


def calibrate(rows, curves):
    """Keys are (scroll, excluded training z); None uses all training blocks."""
    out = {}
    for obj in dict.fromkeys(r["scroll"] for r in rows):
        eligible = [
            r
            for r in rows
            if r["scroll"] == obj
            and r["split"] == "train"
            and curves.get(r["site"]) is not None
        ]
        for z in [
            None,
            *sorted(
                {
                    r["index"][0]
                    for r in rows
                    if r["scroll"] == obj and r["split"] == "train"
                }
            ),
        ]:
            fit = [curves[r["site"]] for r in eligible if r["index"][0] != z]
            if not fit:
                raise ValueError(f"no calibration outside {obj}, z={z}")
            curve = np.mean(fit, axis=0)
            out[obj, z] = {
                "scroll": obj,
                "excluded_z": z,
                "n": len(fit),
                "delta2": select_shift(curve),
                "contrast": curve.tolist(),
            }
    return out


def disjoint(entry, depth, origin):
    """Drop *both* ends of any collision in *both* arms after global rounding."""
    voxels = [np.rint(a).astype("i4") - origin for a in (entry, depth)]
    keep = np.ones(len(entry), bool)
    for v in voxels:
        key = np.ravel_multi_index(v.T, (128,) * 3)
        _, inv, n = np.unique(key, return_inverse=True, return_counts=True)
        keep &= n[inv] == 1
    return keep, np.any(voxels[0] != voxels[1], axis=1)


def load_profiles(split, folder=PROFILES):
    with np.load(folder / f"{split}.npz") as data:
        return dict(data)


def blocks(data):
    for j, name in enumerate(data["site"]):
        yield str(name), slice(*data["offsets"][j : j + 2]), int(data["delta2"][j])


def build_profiles(rows, weights):
    curves = {}
    for r in rows:
        if r["split"] != "train":
            continue
        key = r["site"]
        rays = np.load(RAYS / (key + ".npy"))
        with np.load(sample_path(r)) as f:
            curves[key] = contrast(rays, f["segment"], f["y"], weights[key][1])
    table = calibrate(rows, curves)
    write_json(PROFILES / "calibration.json", list(table.values()))
    write_json(PROFILES / "sites.json", rows)
    for split in ("train", "test"):
        records = [r for r in rows if r["split"] == split]
        offsets = np.cumsum([0] + [r["supported"] for r in records], dtype="i4")
        size = int(offsets[-1])
        data = {
            "site": np.array([r["site"] for r in records]),
            "offsets": offsets,
            "ink": np.empty(size, "u1"),
            "segment": np.empty(size, "u1"),
            "rays": np.empty((size, 25), "<u2"),
            "mesh_delta2": np.empty(size, "i1"),
            "delta2": np.empty(len(records), "i1"),
        }
        if split == "train":
            data.update(
                quarters=np.empty(size, "u1"),
                sampled=np.empty(size, bool),
                matched=np.zeros(size, bool),
            )
        pairs = []
        for j, r in enumerate(records):
            key = r["site"]
            sl = slice(*offsets[j : j + 2])
            z = r["index"][0] if split == "train" else None
            step = table[r["scroll"], z]["delta2"]
            data["delta2"][j] = step
            data["rays"][sl] = np.load(RAYS / (key + ".npy"))
            with np.load(sample_path(r)) as s:
                xyz, n = s["xyz"], s["normal"]
                data["ink"][sl], data["segment"][sl] = s["y"], s["segment"]
                pairs.append(s["pairs"] + sl.start)
                # The stored mesh is at one of seven half-integer offsets from entry.
                back = s["source"] - xyz
                mesh2 = np.rint(2 * (back * n).sum(1)).astype("i1")
                np.testing.assert_allclose(n * mesh2[:, None] * 0.5, back, atol=1e-5)
                data["mesh_delta2"][sl] = mesh2
                if split == "train":
                    q, sampled, y = weights.pop(key)
                    np.testing.assert_array_equal(y, data["ink"][sl])
                    data["quarters"][sl], data["sampled"][sl] = q, sampled
                    origin = np.asarray(r["index"], "i4") * 128
                    a = xyz[sampled, ::-1] + origin.astype("f4")
                    b = (
                        xyz[sampled, ::-1]
                        + (0.5 * step) * n[sampled, ::-1]
                        + origin.astype("f4")
                    )
                    keep, _ = disjoint(a, b, origin)
                    data["matched"][sl][sampled] = keep
        data["pairs"] = np.concatenate(pairs)
        np.savez_compressed(PROFILES / f"{split}.npz", **data)
    if weights:
        raise ValueError("unrecognized training sites")


def grouped(coords, offsets):
    values = pa.FixedSizeListArray.from_arrays(
        pa.array(np.concatenate(coords).ravel()), 3
    )
    return pa.ListArray.from_arrays(offsets, values)


def export(rows):
    train = load_profiles("train")
    spec = {r["site"]: r for r in rows if r["split"] == "train"}
    groups, entry, depth, normals, ids, quarters, cubes = [], [], [], [], [], [], []
    for name, sl, d2 in blocks(train):
        r = spec[name]
        if EXCLUDE in r["segments"]:
            raise ValueError(name)
        with np.load(sample_path(r)) as f:
            xyz, n = f["xyz"][:, ::-1], f["normal"][:, ::-1]
        y, seg, matched, sampled = (
            train[k][sl] for k in ("ink", "segment", "matched", "sampled")
        )
        origin = np.asarray(r["index"], "i4") * 128
        a = xyz + origin.astype("f4")
        b = xyz + n * (d2 * 0.5) + origin.astype("f4")
        keep, moved = disjoint(a[matched], b[matched], origin)
        if not keep.all():
            raise ValueError(f"unresolved collision in {name}")
        scroll = "PHerc" + r["scroll"]
        cubes.append(
            {
                "site": name,
                "scroll": scroll,
                "volume_id": SCANS[r["scroll"]][:14],
                "z0": origin[0],
                "y0": origin[1],
                "x0": origin[2],
                "z1": origin[0] + 128,
                "y1": origin[1] + 128,
                "x1": origin[2] + 128,
                "sampled": sampled.sum(),
                "sampled_ink": y[sampled].sum(),
                "matched": matched.sum(),
                "matched_ink": y[matched].sum(),
                "delta_voxels": 0.5 * d2,
                "moved_voxels": moved.sum(),
                "ct_sha256": r["ct_sha256"],
            }
        )
        for j, sid in enumerate(r["segments"]):
            for k, label in enumerate(("no_ink", "ink")):
                idx = np.flatnonzero(matched & (seg == j) & (y == k)).astype("i4")
                if not len(idx):
                    continue
                groups.append(
                    {
                        "scroll": scroll,
                        "scribble_id": f"{name}:{sid}:{label}",
                        "label": label,
                        "source": "reader-v2-pseudo",
                        "grown": False,
                    }
                )
                entry.append(a[idx])
                depth.append(b[idx])
                normals.append(n[idx])
                ids.append(idx)
                quarters.append(train["quarters"][sl][idx])
    with (TARGETS / "cubes.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(cubes[0]))
        w.writeheader()
        w.writerows(cubes)
    offsets = np.cumsum([0] + [len(idx) for idx in ids], dtype="i4")
    common = pa.Table.from_pylist(groups)
    original = pq.read_table(SOFT / "stos.parquet")
    baseline = original.append_column("grown", pa.array(np.zeros(len(original), bool)))
    manifest = json.loads((SOFT / "train.json").read_text())
    for arm, t in [
        ("soft", baseline),
        ("entry", common.append_column("points_zyx", grouped(entry, offsets))),
        ("depth", common.append_column("points_zyx", grouped(depth, offsets))),
    ]:
        pq.write_table(t, TARGETS / f"{arm}.parquet", compression="zstd")
        write_json(
            TARGETS / f"{arm}.json",
            [{**r, "labels": f"{arm}.parquet"} for r in manifest],
        )
    aligned = common.select(["scribble_id"]).append_column(
        "normals_zyx", grouped(normals, offsets)
    )
    for k, v in [("point_id", ids), ("quarters", quarters)]:
        aligned = aligned.append_column(
            k, pa.ListArray.from_arrays(offsets, pa.array(np.concatenate(v)))
        )
    pq.write_table(aligned, TARGETS / "alignment.parquet", compression="zstd")
    for obj in TRAIN:
        print(
            obj,
            {
                k: int(sum(c[k] for c in cubes if c["scroll"] == "PHerc" + obj))
                for k in ("sampled", "matched", "matched_ink", "moved_voxels")
            },
        )


def main():
    verify_sources()
    rows = sites()
    PROFILES.mkdir(parents=True, exist_ok=True)
    TARGETS.mkdir(parents=True, exist_ok=True)
    build_profiles(rows, confidence())
    export(rows)


if __name__ == "__main__":
    main()
