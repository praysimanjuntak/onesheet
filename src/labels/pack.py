"""Export a small coordinate-only release and reconstruct the training cache from it."""

import argparse
import csv
import json
import shutil
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from sources import EXCLUDE, READER, ROOT, SRC, TRAIN, chunk, digest, volume

PACK = ROOT / "release"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def pairs_for(site, info, sample, quality):
    # Local point IDs refer to the corresponding lossless sample file. Include
    # both absolute endpoints so consumers need not depend on our sampler.
    ij = sample["pairs"]
    origin = np.asarray(info["index"], "f4") * 128
    data = {"site": [site] * len(ij), "scroll": ["PHerc" + info["scroll"]] * len(ij)}
    for side, k in zip("ab", ij.T, strict=True):
        data[side + "_id"] = k
        data[side + "_ink"] = sample["y"][k]
        data[side + "_segment"] = np.asarray(info["segments"])[sample["segment"][k]]
        data[side + "_contrast"] = sample["contrast"][k]
        for axis, col in enumerate("zyx"):
            data[f"{side}_{col}"] = origin[axis] + sample["xyz"][k, 2 - axis]
    data["separation_vx"] = np.linalg.norm(
        sample["xyz"][ij[:, 0]] - sample["xyz"][ij[:, 1]], axis=1
    )
    expected = np.array([(int(r["a_id"]), int(r["b_id"])) for r in quality])
    if not np.array_equal(ij, expected):
        raise ValueError(f"{site}: confidence does not correspond to input pairs")
    data["votes"] = np.array([int(r["votes"]) for r in quality], dtype="u1")
    data["stable"] = np.array([r["stable"] == "1" for r in quality])
    return pa.table(data)


def export(folder):
    folder.mkdir(parents=True, exist_ok=True)
    sites = json.loads((ROOT / "points/sites.json").read_text())
    quality = defaultdict(list)
    with (ROOT / "review/confidence.csv").open() as f:
        for row in csv.DictReader(f):
            quality[row["site"]].append(row)
    release = {
        "source": READER,
        "geometry": json.loads((SRC / "geometry.json").read_text()),
        "orientation": json.loads((ROOT / "points/orientation.json").read_text()),
        "volume": {obj: volume(obj) for obj in TRAIN},
        "excluded_9b": EXCLUDE,
        "sites": sites,
    }
    for split in ("train", "test"):
        labels, pairs, manifest = [], [], []
        out = folder / split
        (out / "samples").mkdir(exist_ok=True, parents=True)
        for obj in TRAIN:
            name = "PHerc" + obj
            manifest.append(
                {
                    "name": name,
                    "volume": volume(obj),
                    "labels": f"{split}/stos.parquet",
                    "resolution": 0,
                }
            )
            for r in sites:
                if r["scroll"] != obj or r["split"] != split:
                    continue
                site = r["site"]
                with np.load(ROOT / "points" / (site + ".npz")) as f:
                    d = dict(f)
                np.savez_compressed(out / "samples" / (site + ".npz"), **d)
                origin = np.array(r["index"], "f4") * 128
                r["ct_sha256"] = digest(Path(chunk(obj, r["index"]).filename))
                # Compact point sets, not connected polylines. Pass --tube-radius 0.
                for seg, sid in enumerate(r["segments"]):
                    for y, label in enumerate(("no_ink", "ink")):
                        ids = np.flatnonzero((d["segment"] == seg) & (d["y"] == y))
                        if not len(ids):
                            continue
                        labels.append(
                            {
                                "scroll": name,
                                "scribble_id": f"{site}:{sid}:{label}",
                                "label": label,
                                "source": "reader-v2-pseudo",
                                "points_zyx": d["xyz"][ids, ::-1] + origin,
                            }
                        )
                if len(d["pairs"]):
                    pairs.append(pairs_for(site, r, d, quality[site]))
        offsets = np.cumsum(
            [0] + [len(row["points_zyx"]) for row in labels], dtype=np.int32
        )
        flat = pa.array(
            np.concatenate([row.pop("points_zyx") for row in labels]).ravel()
        )
        coords = pa.ListArray.from_arrays(
            offsets, pa.FixedSizeListArray.from_arrays(flat, 3)
        )
        table = pa.Table.from_pylist(labels).append_column("points_zyx", coords)
        pq.write_table(table, out / "stos.parquet", compression="zstd")
        pq.write_table(
            pa.concat_tables(pairs), out / "pairs.parquet", compression="zstd"
        )
        write_json(folder / (split + ".json"), manifest)
        print(
            split,
            len(labels),
            "point groups,",
            offsets[-1],
            "anchors,",
            sum(len(p) for p in pairs),
            "pairs",
        )
    write_json(folder / "provenance.json", release)
    for name in ("render_check.json", "registration.json", "review.csv", "blind.csv"):
        shutil.copyfile(ROOT / "review" / name, folder / name)
    for name in ("review.json", "blind_review.json"):
        shutil.copyfile(Path(__file__).with_name(name), folder / name)
    (folder / "SHA256SUMS").write_text(
        "".join(
            f"{digest(p)}  {p.relative_to(folder)}\n"
            for p in sorted(folder.rglob("*"))
            if p.is_file() and p.name != "SHA256SUMS"
        )
    )


def hydrate(folder):
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        expected, p = line.split("  ", 1)
        if digest(folder / p) != expected:
            raise ValueError(f"bad checksum: {p}")
    sites = json.loads((folder / "provenance.json").read_text())["sites"]
    out = ROOT / "points"
    out.mkdir(exist_ok=True, parents=True)

    def materialize(r):
        name = r["site"] + ".npz"
        if r["scroll"] not in TRAIN or EXCLUDE in r["segments"]:
            raise ValueError(f"unexpected input {name}")
        path = Path(chunk(r["scroll"], r["index"]).filename)
        if digest(path) != r["ct_sha256"]:
            raise ValueError(f"CT changed: {path}")
        with np.load(folder / r["split"] / "samples" / name) as sample:
            np.savez(out / name, **sample)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(materialize, sites))
    write_json(out / "sites.json", sites)
    print("Hydrated", len(sites), "blocks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["export", "hydrate"])
    parser.add_argument("path", nargs="?", type=Path, default=PACK)
    args = parser.parse_args()
    (export if args.mode == "export" else hydrate)(args.path)
