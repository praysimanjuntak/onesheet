"""Native STOS targets on the selected matched points, original and registered.

Both Parquet files hold exactly points[selected] of the 327 allowed cubes at the
published float32 global ZYX, grouped by site, segment and class in the v0.5
export order; only the class differs. Segments come from the checksummed release
samples, never masks. `--flywheel` then rasterizes every cube of both files with
the pinned loader and compares it to the points.npz selection.
"""

import argparse
import csv
from collections import Counter, defaultdict

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from depth_data import grouped
from depth_rays import sample_path
from matched_ct import HOME, training_points
from matched_labels import published, verified
from pack import write_json
from score import OUT
from sources import EXCLUDE, SCANS, TRAIN, digest, volume
from verify_depth import FLY, MODULES, check_cube, loader

STOS = HOME / "stos"
ARMS = ("original", "registered")


def selection():
    """Allowed cubes as (spec, native origin, selected rows), and the points table."""
    specs, d = training_points("point_id", *ARMS)
    offsets, chosen = d["offsets"], d["selected"]
    cubes = [
        (r, np.asarray(r["index"], "i4") * 128, lo + np.flatnonzero(chosen[lo:hi]))
        for r, lo, hi in zip(specs, offsets[:-1], offsets[1:], strict=True)
    ]
    return cubes, d


def targets(cubes, d):
    """Both arms' STOS tables and the cubes.csv rows; each selected point once."""
    sums = published()
    groups, points, rows = defaultdict(list), defaultdict(list), []
    for r, origin, take in cubes:
        name, scroll = r["site"], "PHerc" + r["scroll"]
        if EXCLUDE in r["segments"]:
            raise ValueError(name)
        ids, zyx = d["point_id"][take], d["zyx"][take]
        with np.load(verified(sample_path(r), sums)) as f:
            seg = f["segment"][ids]
            np.testing.assert_array_equal(
                zyx, f["xyz"][ids, ::-1] + origin.astype("f4"), err_msg=name
            )
        local = np.rint(zyx).astype("i4") - origin
        if len(np.unique(np.ravel_multi_index(local.T, (128,) * 3))) != len(take):
            raise ValueError(f"rounded voxel collision in {name}")
        y = {arm: d[arm][take] for arm in ARMS}
        for arm, labels in y.items():
            for j, sid in enumerate(r["segments"]):
                for k, label in enumerate(("no_ink", "ink")):
                    idx = np.flatnonzero((seg == j) & (labels == k))
                    if not len(idx):
                        continue
                    groups[arm].append(
                        {
                            "scroll": scroll,
                            "scribble_id": f"{name}:{sid}:{label}",
                            "label": label,
                            "source": "reader-v2-pseudo",
                            "grown": False,
                        }
                    )
                    points[arm].append(zyx[idx])
        rows.append(
            {
                "site": name,
                "scroll": scroll,
                "volume_id": SCANS[r["scroll"]][:14],
                **{
                    f"{axis}{end}": int(o) + 128 * end
                    for end in (0, 1)
                    for axis, o in zip("zyx", origin, strict=True)
                },
                "points": len(take),
                "original_ink": int(y["original"].sum()),
                "registered_ink": int(y["registered"].sum()),
                "changed": int(np.count_nonzero(y["original"] != y["registered"])),
                "ct_sha256": r["ct_sha256"],
            }
        )
    tables = {}
    for arm in ARMS:
        offsets = np.cumsum([0] + [len(p) for p in points[arm]], dtype="i4")
        if offsets[-1] != np.count_nonzero(d["selected"]):
            raise ValueError(f"{arm}: selected points without a target")
        tables[arm] = pa.Table.from_pylist(groups[arm]).append_column(
            "points_zyx", grouped(points[arm], offsets)
        )
    return tables, rows


def replay(cubes, d, rows):
    """Rasterize every cube of both files with Flywheel against points.npz."""
    arms = {}
    for arm in ARMS:
        path = STOS / f"{arm}.parquet"
        index = loader(path)
        counts = defaultdict(Counter)
        for (r, origin, take), row in zip(cubes, rows, strict=True):
            y = d[arm][take]
            voxels = np.rint(d["zyx"][take]).astype("i4") - origin
            check_cube(index, row, origin, voxels, y)
            counts[r["scroll"]].update(blocks=1, points=len(y), ink=int(y.sum()))
        arms[arm] = {
            "objects": dict(counts),
            "all": sum(counts.values(), Counter()),
            "sha256": digest(path),
        }
        print(arm, arms[arm]["all"], flush=True)
    write_json(
        OUT / "matched-consumer.json", {"flywheel": FLY, "files": MODULES, "arms": arms}
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--flywheel",
        action="store_true",
        help="Then replay both files with the pinned Flywheel checkout on PYTHONPATH",
    )
    args = p.parse_args()
    cubes, d = selection()
    tables, rows = targets(cubes, d)
    STOS.mkdir(parents=True, exist_ok=True)
    with (STOS / "cubes.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for arm, table in tables.items():
        pq.write_table(table, STOS / f"{arm}.parquet", compression="zstd")
        write_json(
            STOS / f"{arm}.json",
            [
                {
                    "name": "PHerc" + obj,
                    "volume": volume(obj),
                    "labels": f"{arm}.parquet",
                    "resolution": 0,
                }
                for obj in TRAIN
            ],
        )
        print(
            arm,
            len(table),
            "groups,",
            sum(r["points"] for r in rows),
            "points,",
            sum(r[arm + "_ink"] for r in rows),
            "ink",
            flush=True,
        )
    if args.flywheel:
        replay(cubes, d, rows)


if __name__ == "__main__":
    main()
