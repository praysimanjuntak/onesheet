"""Export complete native STOS files; verify every rasterized voxel with Flywheel."""

import argparse

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from depth_data import grouped
from gap_data import HOME, PLAN, load, training
from pack import write_json
from score import OUT
from sources import SCANS, TRAIN, digest, volume
from verify_depth import FLY, MODULES, check_cube, loader

STOS = HOME / "stos"


def table(rows, arrays):
    offsets = np.cumsum([0] + [len(a) for a in arrays], dtype="i4")
    return pa.Table.from_pylist(rows).append_column(
        "points_zyx", grouped(arrays, offsets)
    )


def surface(d, specs):
    rows, points = [], []
    for j, spec in enumerate(specs):
        sl = slice(*d["offsets"][j : j + 2])
        for seg, sid in enumerate(spec["segments"]):
            here = d["segment"][sl] == seg
            for y, label in enumerate(("no_ink", "ink")):
                take = here & (d["ink"][sl] == y)
                if take.any():
                    rows.append(
                        {
                            "scroll": "PHerc" + spec["scroll"],
                            "scribble_id": f"{spec['site']}:{sid}:{label}",
                            "label": label,
                            "source": "reader-v2-pseudo",
                            "grown": False,
                        }
                    )
                    points.append(d["points_zyx"][sl][take])
    if sum(map(len, points)) != len(d["ink"]):
        raise ValueError("incomplete surface grouping")
    return table(rows, points)


def extras(d, specs, col):
    rows, points = [], []
    for j, spec in enumerate(specs):
        sl = slice(*d["extra_offsets"][j : j + 2])
        if sl.start == sl.stop:
            continue
        rows.append(
            {
                "scroll": "PHerc" + spec["scroll"],
                "scribble_id": f"{spec['site']}:offset:no_ink",
                "label": "no_ink",
                "source": "blind-offset" if col == 0 else "ct-gap-candidate",
                "grown": False,
            }
        )
        points.append(
            d["extra_voxel_zyx"][sl, col] + np.array(spec["index"], "f4") * 128
        )
    return table(rows, points)


def replay(d, specs, col, path):
    index = loader(path)
    total = 0
    for j, spec in enumerate(specs):
        obj = spec["scroll"]
        sl = slice(*d["offsets"][j : j + 2])
        voxels, labels = d["voxel_zyx"][sl], d["ink"][sl]
        if col >= 0:
            ex = slice(*d["extra_offsets"][j : j + 2])
            new = d["extra_voxel_zyx"][ex, col]
            voxels = np.concatenate((voxels, new))
            labels = np.concatenate((labels, np.zeros(len(new), "u1")))
        row = {"scroll": "PHerc" + obj, "volume_id": SCANS[obj][:14]}
        check_cube(index, row, np.asarray(spec["index"], "i4") * 128, voxels, labels)
        total += len(labels)
    return {
        "blocks": len(specs),
        "points": total,
        "ink": int(d["ink"].sum()),
        "sha256": digest(path),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--flywheel", action="store_true")
    args = p.parse_args()
    STOS.mkdir(exist_ok=True, parents=True)
    d, specs = load(), list(training().values())
    base = surface(d, specs)
    arms = {}
    for col, arm in enumerate(PLAN["arms"], -1):
        t = base if col == -1 else pa.concat_tables([base, extras(d, specs, col)])
        path = STOS / f"{arm}.parquet"
        pq.write_table(t, path, compression="zstd")
        write_json(
            path.with_suffix(".json"),
            [
                {
                    "name": "PHerc" + obj,
                    "volume": volume(obj),
                    "labels": path.name,
                    "resolution": 0,
                }
                for obj in TRAIN
            ],
        )
        if args.flywheel:
            arms[arm] = replay(d, specs, col, path)
            print(arm, arms[arm], flush=True)
    if args.flywheel:
        write_json(
            OUT / "gap-consumer.json", {"flywheel": FLY, "files": MODULES, "arms": arms}
        )


if __name__ == "__main__":
    main()
