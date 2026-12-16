"""Verified 74-cube PHerc0009B targets. Requires only NumPy and Python 3.12+."""

import argparse
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np

EXCLUDE = {
    "0009B_27_35_52",
    "0009B_30_33_19",
    "0009B_31_36_36",
    "0009B_33_36_28",
    "0009B_34_36_29",
    "0009B_37_32_28",
}
BASE = Path(__file__).resolve().parent


def original(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"wrong source archive: {path}")
    return ZipFile(path)


def unpack(z, path):
    with np.load(io.BytesIO(z.read(path))) as f:
        return dict(f)


def subset(data):
    group_site = np.asarray([g.split(":")[0] for g in data["scribble_id"]])
    valid = ~np.isin(group_site, list(EXCLUDE))
    lengths = np.diff(data["offsets"])
    keep = np.repeat(valid, lengths)
    names, block = np.unique(group_site[valid], return_inverse=True)
    result = {
        k: data[k][keep]
        for k in (
            "points_zyx",
            "normals_zyx",
            "origin_zyx",
            "voxel_zyx",
            "ink",
            "point_id",
        )
    }
    result.update(
        site=names,
        block=np.repeat(block, lengths[valid]).astype("u1"),
        scribble_id=data["scribble_id"][valid],
        offsets=np.cumsum(np.r_[0, lengths[valid]], dtype="i4"),
    )
    if "air_parent" in data:
        result["quarters"] = data["quarters"][keep]
        remap = np.cumsum(keep, dtype="i4") - 1
        for field, ancillary in [
            ("air_parent", ("air_voxel_zyx", "air_gray", "air_step")),
            ("rank", ("votes",)),
            ("both", ()),
        ]:
            idx = data[field]
            active = keep[idx[:, 0]]
            if not (keep[idx] == active[:, None]).all():
                raise ValueError("cross-cube reference")
            result[field] = remap[idx[active]]
            for k in ancillary:
                result[k] = data[k][active]
    return result


def rebuild(normals, contrast, dest):
    with original(
        normals, "60c8a6b16bba195f8349409cc28df2efb7372fa2c89fb06fd337bcb46104f9e9"
    ) as z:
        uniform = unpack(z, "onesheet-9b-normals/uniform.npz")
        soft = unpack(z, "onesheet-9b-normals/soft.npz")
    with original(
        contrast, "69e3d4235b570ea1f9c75731c2b74a2ed235e387a72f6c064d7a9d8829f1548d"
    ) as z:
        d = unpack(z, "onesheet-9b-contrast/contrast.npz")
    for k, v in uniform.items():
        np.testing.assert_array_equal(d[k], v)
    dest.mkdir(parents=True, exist_ok=True)
    for name, source in [("uniform", d), ("soft", soft)]:
        np.savez_compressed(dest / (name + ".npz"), **subset(source))


def load(arm="uniform", folder=BASE):
    if arm not in ("uniform", "soft"):
        raise ValueError("choose exactly one of uniform or soft")
    with np.load(folder / (arm + ".npz")) as f:
        return dict(f)


def cube(data, site, *, gap=None):
    """Return a fresh 128³ ZYX int8 target: -1 ignore, 0 blank, 1 ink."""
    ids = np.flatnonzero(data["site"] == site)
    if len(ids) != 1:
        raise KeyError(f"not a training cube: {site}")
    here = data["block"] == ids[0]
    y = np.full((128,) * 3, -1, "i1")
    y[tuple(data["voxel_zyx"][here].T)] = data["ink"][here]
    if gap is not None:
        if gap not in ("ink", "blank") or "air_parent" not in data:
            raise ValueError("only Uniform supports gap='ink' or gap='blank'")
        keep = here[data["air_parent"][:, 0]]
        points = data["air_voxel_zyx"][keep, int(gap == "blank")]
        y[tuple(points.T)] = 0
    return y


def verify(folder):
    a, b = load("uniform", folder), load("soft", folder)
    for k in ("site", "block", "scribble_id", "offsets", "ink"):
        np.testing.assert_array_equal(a[k], b[k])
    assert len(a["site"]) == 74 and not set(a["site"]) & EXCLUDE
    assert len(a["ink"]) == 131525 and a["ink"].sum() == 19177
    assert len(a["rank"]) == 215 and len(a["both"]) == 37
    for parent in ("air_parent", "rank", "both"):
        assert (np.ptp(a["block"][a[parent]], axis=1) == 0).all()
    for field, labels in [
        ("rank", [1, 0, 0]),
        ("both", [1, 1]),
        ("air_parent", [1, 0]),
    ]:
        assert (a["ink"][a[field]] == labels).all()
    np.testing.assert_array_equal(np.sort(a["rank"][:, 1]), np.sort(a["rank"][:, 2]))
    for data in (a, b):
        np.testing.assert_array_equal(
            np.rint(data["points_zyx"]).astype("i4") - data["origin_zyx"],
            data["voxel_zyx"],
        )
    total = 0
    for j, site in enumerate(a["site"]):
        counts = None
        for data in (a, b):
            here = data["block"] == j
            assert (
                data["origin_zyx"][here] == np.array(site.split("_")[1:], int) * 128
            ).all()
            y = cube(data, site)
            assert np.count_nonzero(y >= 0) == int(here.sum())
            np.testing.assert_array_equal(
                y[tuple(data["voxel_zyx"][here].T)], data["ink"][here]
            )
            current = np.bincount(data["ink"][here], minlength=2)
            if counts is not None:
                np.testing.assert_array_equal(counts, current)
            counts = current
        baseline = cube(a, site)
        n = int(np.count_nonzero(here[a["air_parent"][:, 0]]))
        for mode in ("ink", "blank"):
            changed = cube(a, site, gap=mode)
            diff = changed != baseline
            assert (
                diff.sum() == n
                and np.all(baseline[diff] == -1)
                and np.all(changed[diff] == 0)
            )
        total += n
    assert total == 9869
    print(
        "Verified 74 cubes: 19,177 ink + 112,348 blank per arm; 9,869 optional gap voxels per control."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--rebuild", type=Path, nargs=2, metavar=("NORMALS_ZIP", "CONTRAST_ZIP")
    )
    p.add_argument("--folder", type=Path, default=BASE)
    args = p.parse_args()
    if args.rebuild:
        rebuild(*args.rebuild, args.folder)
    verify(args.folder)
