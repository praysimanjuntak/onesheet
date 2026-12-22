"""Export each v0.7 scroll in the sparse NPZ layout understood by split74.cube."""

import csv
import json
import tempfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from bundle import DIST, archive, source_file
from gap_data import HOME, load, training
from pack import write_json
from score import OUT
from sources import digest, volume
from split74 import cube

OBJECTS = ("0500P2", "0814")


def subset(data, specs, obj):
    sites, groups, sizes, indices, extras, blocks = [], [], [], [], [], []
    for j, spec in enumerate(specs):
        if spec["scroll"] != obj:
            continue
        site = spec["site"]
        sites.append(site)
        sl = slice(*data["offsets"][j : j + 2])
        extras.append(np.arange(*data["extra_offsets"][j : j + 2]))
        start = sl.start
        for s, sid in enumerate(spec["segments"]):
            for label, key in enumerate(("no_ink", "ink")):
                ids = np.flatnonzero(
                    (data["segment"][sl] == s) & (data["ink"][sl] == label)
                )
                if len(ids):
                    groups.append(f"{site}:{sid}:{key}")
                    sizes.append(len(ids))
                    blocks.append(len(sites) - 1)
                    indices.append(start + ids)
    idx, ex = np.concatenate(indices), np.concatenate(extras)
    points = {
        k: data[k][idx]
        for k in ("points_zyx", "normals_zyx", "voxel_zyx", "ink", "point_id")
    }
    lookup = np.full(len(data["ink"]), -1, "i4")
    lookup[idx] = np.arange(len(idx))
    # v0.7: blind/blank/ink. split74: checked ink/blank.
    parents = lookup[data["extra_parent"][ex, 2:0:-1]]
    if (parents < 0).any() or not (points["ink"][parents] == [1, 0]).all():
        raise ValueError("wrong parent or wrong class")
    block = np.repeat(np.array(blocks, "u1"), sizes)
    origins = np.array([s.split("_")[1:] for s in sites], "i4") * 128
    return dict(
        **points,
        block=block,
        origin_zyx=origins[block],
        site=np.array(sites),
        scribble_id=np.array(groups),
        offsets=np.cumsum([0, *sizes], dtype="i4"),
        air_parent=parents,
        air_voxel_zyx=data["extra_voxel_zyx"][ex, 2:0:-1],
        air_gray=data["extra_gray"][ex, 2:0:-1],
        air_step=data["step"][ex],
    )


def check(pack, source, obj, arm):
    """Compare every label and voxel against the original, Flywheel-checked Parquet."""
    table = pq.read_table(source, filters=[("scroll", "=", "PHerc" + obj)])
    expected = {}
    for key, label, pts in zip(
        table["scribble_id"], table["label"], table["points_zyx"], strict=True
    ):
        site = key.as_py().split(":")[0]
        xyz = pts.values.flatten().to_numpy().reshape(-1, 3)
        origin = np.array(site.split("_")[1:], int) * 128
        local = np.rint(xyz).astype(int) - origin
        expected.setdefault(site, []).append((local, label.as_py() == "ink"))
    if set(expected) != set(pack["site"]):
        raise ValueError("missing or extra cube")
    for site, rows in expected.items():
        target = cube(pack, site, gap=arm if arm != "none" else None)
        if (target >= 0).sum() != sum(len(v) for v, _ in rows):
            raise ValueError(f"point count changed: {site}")
        for v, label in rows:
            if not (target[tuple(v.T)] == label).all():
                raise ValueError(f"voxel changed: {site}")


def main():
    data, specs = load(), list(training().values())
    arms = json.loads((OUT / "gap-consumer.json").read_text())["arms"]
    files = {a: HOME / "stos" / f"{a}.parquet" for a in ("none", "ink", "blank")}
    if any(digest(p) != arms[a]["sha256"] for a, p in files.items()):
        raise ValueError("expected original v0.7 STOS files")
    DIST.mkdir(exist_ok=True, parents=True)
    summary = {}
    for obj in OBJECTS:
        name = "onesheet-" + obj.lower()
        pack = subset(data, specs, obj)
        with tempfile.TemporaryDirectory(dir=DIST) as tmp:
            d = Path(tmp)
            np.savez_compressed(d / "surface.npz", **pack)
            with np.load(d / "surface.npz", allow_pickle=False) as z:
                stored = dict(z)
            for arm, source in files.items():
                check(stored, source, obj, arm)
            with (OUT / "gap-support.csv").open() as f:
                rows = [r for r in csv.DictReader(f) if r["scroll"] == "PHerc" + obj]
            if [r["site"] for r in rows] != pack["site"].tolist():
                raise ValueError("wrong manifest order")
            with (d / "cubes.csv").open("w") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            summary[obj] = {
                "cubes": len(rows),
                "surface": len(pack["ink"]),
                "ink": int(pack["ink"].sum()),
                "extra_per_arm": len(pack["air_step"]),
                "checked_cubes": 3 * len(rows),
                "volume": volume(obj),
            }
            write_json(d / "source.json", summary[obj])
            text = (
                Path("README.md")
                .read_text()
                .split("## Native per-scroll NPZ controls\n")[1]
                .split("\n## ")[0]
            )
            (d / "README.md").write_text(f"# PHerc{obj} per-scroll controls\n" + text)
            members = [
                *sorted(d.iterdir()),
                source_file(Path("split74.py")),
                Path("LICENSE"),
            ]
            sums = d / "SHA256SUMS"
            sums.write_text("".join(f"{digest(p)}  {p.name}\n" for p in members))
            out = DIST / f"{name}.zip"
            archive(out, [(p, Path(name) / p.name) for p in [*members, sums]])
            summary[obj]["sha256"] = digest(out)
            out.with_suffix(".zip.sha256").write_text(
                f"{summary[obj]['sha256']}  {out.name}\n"
            )
    write_json(OUT / "native-packs.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
