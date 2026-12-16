"""Carry conservative canvas targets into STOS without changing held-out sites."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from core_data import BASE, PACK, RADIUS, read_png, write_csv
from pack import PACK as INPUT
from pack import write_json
from sources import digest


def keep_labels(mask, rc, y):
    # Site UV coordinates are pixel centers on a finer lattice. Reject any
    # tie landing on the opposite class rather than relabeling a 3D anchor.
    pixels = np.floor(rc + 0.5).astype(int)
    return mask[tuple(pixels.T)] == y + 1


def filter_groups(full, grouped):
    """Keep original point coordinates, class and group identity in Villa STOS."""
    coords = full["points_zyx"].combine_chunks()
    take = [grouped[k] for k in full["scribble_id"].to_pylist()]
    if not np.array_equal(np.diff(coords.offsets.to_numpy()), [len(t) for t in take]):
        raise ValueError("3D group order mismatch")
    offsets = np.cumsum([0] + [int(t.sum()) for t in take], dtype="i4")
    pts = pa.ListArray.from_arrays(
        offsets, coords.values.filter(pa.array(np.concatenate(take)))
    )
    return full.set_column(
        full.schema.get_field_index("points_zyx"), "points_zyx", pts
    ).filter(pa.array(np.diff(offsets) > 0))


def build():
    info = json.loads((INPUT / "provenance.json").read_text())
    sites = [r for r in info["sites"] if r["split"] == "train"]
    by_sid = defaultdict(list)
    keep = {}
    grouped = {}
    for s in sites:
        site = s["site"]
        with np.load(INPUT / "train/samples" / f"{site}.npz") as a:
            seg, y, rc = a["segment"], a["y"], a["rc"]
        keep[site] = np.zeros(len(y), bool)
        for i, sid in enumerate(s["segments"]):
            ids = np.flatnonzero(seg == i)
            if len(ids):
                by_sid[sid].append((site, ids, rc[ids], y[ids]))
    with (BASE / "canvases.csv").open() as f:
        records = list(csv.DictReader(f))
    with (PACK / "core.csv").open() as f:
        stats = {r["sid"]: r for r in csv.DictReader(f)}
    for row in records:
        sid = row["sid"]
        path = PACK / f"{sid}.png"
        stat = stats[sid]
        if digest(path) != stat["sha256"] or not all(
            0 <= int(row[k]) <= RADIUS for k in ("dy", "dx")
        ):
            raise ValueError(sid)
        # The original class at p is the registered class at p-delta. Since
        # both belong to the homogeneous square, a retained class never flips.
        row.update(
            ink=stat["ink"], no_ink=stat["background"], changed=0, sha256=stat["sha256"]
        )
        mask = read_png(path)
        for site, ix, uv, y in by_sid[sid]:
            active = keep_labels(mask, uv, y)
            keep[site][ix] = active
            for k, label in enumerate(("no_ink", "ink")):
                if (y == k).any():
                    grouped[f"{site}:{sid}:{label}"] = active[y == k]
        del mask
    write_csv("canvases.csv", records)
    full = pq.read_table(INPUT / "train/stos.parquet")
    result = filter_groups(full, grouped)
    pq.write_table(result, PACK / "stos.parquet", compression="zstd")
    pairs = pq.read_table(INPUT / "train/pairs.parquet")
    ok = [
        keep[site][i] and keep[site][j]
        for site, i, j in zip(
            *(pairs[c].to_pylist() for c in ("site", "a_id", "b_id")), strict=True
        )
    ]
    pairs = pairs.filter(pa.array(ok))
    pq.write_table(pairs, PACK / "pairs.parquet", compression="zstd")
    manifest = json.loads((INPUT / "train.json").read_text())
    for r in manifest:
        r["labels"] = "stos.parquet"
    write_json(PACK / "train.json", manifest)
    report = {
        "anchors": len(result["points_zyx"].combine_chunks().values),
        "groups": len(result),
        "sites": sum(bool(x.any()) for x in keep.values()),
        "pairs": len(pairs),
        "stable_pairs": int(pairs["stable"].to_numpy().sum()),
        "discordant_stable": int(
            (
                (pairs["a_ink"].to_numpy() != pairs["b_ink"].to_numpy())
                & pairs["stable"].to_numpy()
            ).sum()
        ),
    }
    print(report)
    write_json(Path("results/core-stos.json"), report)
    files = [
        "core.csv",
        "overlap.csv",
        "canvases.csv",
        "targets.npz",
        "pairs.parquet",
        "stos.parquet",
        "train.json",
    ]
    for sid in stats:
        files.extend([sid + ".png", sid + "-views.png"])
    with (PACK / "overlap.csv").open() as f:
        files.extend(f"{r['a']}-{r['b']}.npz" for r in csv.DictReader(f))
    (PACK / "SHA256SUMS").write_text(
        "".join(f"{digest(PACK / f)}  {f}\n" for f in sorted(files))
    )


if __name__ == "__main__":
    build()
