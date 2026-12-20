"""Map the three matched training arms back to native grid-20 surface positions."""

import argparse
import json

import numpy as np
import pyarrow.parquet as pq

from blocks import interpolate
from gap_stos import table
from pack import write_json
from rescue_data import CACHE, HOME, PLAN, TRAIN, classify, disagreements
from score import OUT, write_csv
from sources import SCANS, digest, mesh, volume
from verify_depth import check_cube, loader

ARMS = ("fine", "consensus", "hard")
TARGETS = HOME / "targets"


def project(grid, rc):
    i, j = (rc // 20).T
    quad = np.stack(
        (grid[i, j], grid[i, j + 1], grid[i + 1, j], grid[i + 1, j + 1]), axis=1
    )
    xyz, normal, area = interpolate(quad, ((rc % 20 + 0.5) / 20).astype("f4"))
    if (quad <= 0).any() or not np.isfinite(quad).all():
        raise ValueError("incomplete surface cell")
    return xyz[:, ::-1], normal[:, ::-1], (area > 160) & (area < 840)


def unique_voxels(zyx):
    v = np.rint(zyx).astype("i4")
    key = np.ravel_multi_index(v.T, v.max(0) + 1)
    _, group, n = np.unique(key, return_inverse=True, return_counts=True)
    return n[group] == 1


def choose(eligible, overlap, conflict, rng):
    """Same chip/class quota. The hard arm spends half on the strongest disagreements."""
    size = min(PLAN["per_class"], len(overlap))
    baseline = rng.choice(eligible, size=size, replace=False)
    order = rng.permutation(overlap)
    top = np.argsort(-conflict[order], kind="stable")[: size // 2]
    others = np.ones(len(order), bool)
    others[top] = False
    rest = rng.choice(order[others], size=size - len(top), replace=False)
    return baseline, order[:size], np.r_[order[top], rest]


def inventory(manifest):
    gathered = []
    for sid, spec in manifest["segments"].items():
        path = TRAIN / (sid + ".npz")
        root = CACHE / sid
        if digest(path) != spec["chips_sha256"] or any(
            digest(root / k) != v for k, v in spec["mesh_sha256"].items()
        ):
            raise ValueError("changed training chip or mesh")
        grid = mesh(root)
        with np.load(path) as data:
            fine, dual = classify(data["fine"], data["micro"])
            missing = ~data["ct"].any(axis=1)
            fine[missing] = dual[missing] = 0
            scores, origins = data["scores"], data["origin_yx"]
            np.testing.assert_array_equal(dual, data["target"])
            votes = data["conflicts"]
        for k, origin in enumerate(origins):
            np.testing.assert_array_equal(votes[k], disagreements(dual[k], scores[k]))
            rc = np.argwhere((fine[k] != 0) & (scores[k] > 0).all(0))
            p, n, ok = project(grid, rc + origin)
            pos = tuple(rc[ok].T)
            gathered.append(
                (
                    sid,
                    k,
                    p[ok],
                    n[ok],
                    rc[ok].astype("u1"),
                    fine[k][pos],
                    dual[k][pos],
                    votes[k][pos],
                )
            )
    return gathered


def build():
    manifest = json.loads((OUT / "rescue-manifest.json").read_text())
    samples = inventory(manifest)
    # Exclude all copies of a rounded voxel, even for equal classes or different meshes.
    positions = np.concatenate([s[2] for s in samples])
    unique = unique_voxels(positions)
    if not (positions[:, 0] < PLAN["z_stop"]).all():
        raise ValueError("point exceeds training split")
    rng = np.random.default_rng(PLAN["seed"])
    groups, rows = [], []
    points = {a: [] for a in ARMS}
    pixel = {a: [] for a in ARMS}
    normals = {a: [] for a in ARMS}
    start = 0
    for sid, k, p, n, rc, y, dual, votes in samples:
        valid = unique[start : start + len(p)]
        start += len(p)
        for code, label in enumerate(("no_ink", "ink"), 1):
            single = np.flatnonzero(valid & (y == code))
            paired = np.flatnonzero(valid & (dual == code))
            if not len(paired):
                raise ValueError(f"missing paired targets in {sid} chip {k}")
            idx = choose(single, paired, votes, rng)
            name = f"{sid}:{k}:{label}"
            groups.append(
                {
                    "scroll": "PHerc" + PLAN["object"],
                    "scribble_id": name,
                    "label": label,
                    "grown": False,
                }
            )
            rows.append(
                {
                    "group": name,
                    "single": len(single),
                    "paired": len(paired),
                    "each": len(idx[0]),
                    "consensus_2plus": int((votes[idx[1]] >= 2).sum()),
                    "hard_2plus": int((votes[idx[2]] >= 2).sum()),
                }
            )
            for arm, ix in zip(ARMS, idx, strict=True):
                points[arm].append(p[ix])
                pixel[arm].append(rc[ix])
                normals[arm].append(n[ix])
    TARGETS.mkdir(exist_ok=True, parents=True)
    counts = np.array([r["each"] for r in rows])
    index = {
        "group": np.array([r["group"] for r in rows]),
        "offsets": np.cumsum(np.r_[0, counts], dtype="i4"),
    }
    for arm in ARMS:
        source = "2.399um-pseudo" if arm == "fine" else "dual-scan-pseudo"
        t = table([{**g, "source": source} for g in groups], points[arm])
        path = TARGETS / f"{arm}.parquet"
        pq.write_table(t, path, compression="zstd")
        write_json(
            path.with_suffix(".json"),
            [
                {
                    "name": "PHerc" + PLAN["object"],
                    "volume": manifest["volume"],
                    "resolution": 0,
                    "labels": path.name,
                }
            ],
        )
        index[arm + "_yx"] = np.concatenate(pixel[arm])
        index[arm + "_normal_zyx"] = np.concatenate(normals[arm])
    np.savez_compressed(TARGETS / "alignment.npz", **index)
    write_csv("rescue-groups.csv", rows)
    result = {
        "unique_candidates": int(unique.sum()),
        "excluded_collisions": int((~unique).sum()),
        "groups": len(rows),
        "per_arm": int(counts.sum()),
        "ink_per_arm": int(counts[1::2].sum()),
        **{k: sum(r[k] for r in rows) for k in ("consensus_2plus", "hard_2plus")},
    }
    write_json(OUT / "rescue-targets.json", result)
    print(result)


def replay():
    from verify_depth import by_group

    obj = PLAN["object"]
    row = {"scroll": "PHerc" + obj, "volume_id": SCANS[obj][:14]}
    checks = {}
    for arm in ARMS:
        path = TARGETS / f"{arm}.json"
        source = path.with_suffix(".parquet")
        if json.loads(path.read_text()) != [
            {
                "name": row["scroll"],
                "volume": volume(obj),
                "resolution": 0,
                "labels": source.name,
            }
        ]:
            raise ValueError("wrong scan or manifest")
        t = pq.read_table(source)
        offsets, pos = by_group(t, "points_zyx")
        voxels = np.rint(pos).astype("i4")
        if not unique_voxels(pos).all():
            raise ValueError("duplicate target")
        labels = np.repeat(np.array(t["label"].to_pylist()) == "ink", np.diff(offsets))
        cells, group, size = np.unique(
            voxels // 128, axis=0, return_inverse=True, return_counts=True
        )
        index = loader(source)
        for cell, ids in zip(
            cells, np.split(np.argsort(group), size.cumsum()[:-1]), strict=True
        ):
            origin = cell * 128
            if origin[0] + 128 > PLAN["z_stop"]:
                raise ValueError("native box out of bounds")
            check_cube(index, row, origin, voxels[ids] - origin, labels[ids])
        checks[arm] = {
            "blocks": len(cells),
            "points": len(labels),
            "ink": int(labels.sum()),
            "sha256": digest(source),
        }
    write_json(OUT / "rescue-consumer.json", checks)
    print(checks)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--flywheel", action="store_true")
    if cli.parse_args().flywheel:
        replay()
    else:
        build()
