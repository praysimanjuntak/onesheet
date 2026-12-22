"""Build the four-arm targets or fetch the exact public blocks for a U-Net replay."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from ct_boxes import coords
from depth_external import QUERIES
from depth_rays import sample_path
from duet import HOME as DUET
from duet import PACK, SCROLLS
from matched_ct import POINTS
from matched_ct import allowed as training
from matched_labels import published, verified
from pack import write_json
from score import OUT, write_csv
from sources import EXCLUDE, ROOT, SCANS, chunk_path, digest, fetch, volume

HOME = ROOT / "gap"
PROTOCOL = Path(__file__).with_name("gap_protocol.json")
PLAN = json.loads(PROTOCOL.read_text())
TARGETS = HOME / "targets.npz"
MANIFEST = OUT / "gap-manifest.json"
VOLUMES = {
    "0841": "a3f89a97034553f06e01ed4186effe607023e319f983e818bc65f275563f25e9",
    "1447": "422c11fc71f4018fa49fe4ca65bfd1000fad8d06ba3a5e846d42e4285ece3425",
}


def load():
    meta = json.loads(MANIFEST.read_text())
    if (
        digest(PROTOCOL) != meta["protocol_sha256"]
        or digest(TARGETS) != meta["targets_sha256"]
    ):
        raise ValueError("gap targets or protocol do not match their manifest")
    with np.load(TARGETS) as f:
        if f["site"].tolist() != list(training()):
            raise ValueError("unexpected training split or cube order")
        return dict(f)


def block(spec):
    path = chunk_path(spec["scroll"], spec["index"])
    if digest(path) != spec["ct_sha256"]:
        raise ValueError(f"unexpected public CT: {path}")
    return np.memmap(path, mode="r", dtype="u1", shape=(128,) * 3)


def evaluation(obj):
    """Plan from endpoint coordinates only. No labels or partners select the crop."""
    q, meta = PACK / f"{obj}-queries.npz", DUET / f"{obj}-volume.json"
    if digest(q) != QUERIES[obj][0] or digest(meta) != VOLUMES[obj]:
        raise ValueError(f"expected the published Duet coordinates and scan for {obj}")
    manifest = json.loads(meta.read_text())
    if manifest["base"] != volume(obj) + "/0/":
        raise ValueError("unexpected CT volume")
    with np.load(q) as f:
        centres = np.rint(f["zyx"]).astype("i4")
    width = PLAN["cell"]
    groups, ix, counts = np.unique(
        centres.reshape(-1, 3) // width, axis=0, return_inverse=True, return_counts=True
    )
    ids = np.split(np.argsort(ix), counts.cumsum()[:-1])
    lows = groups * width - (PLAN["crop"] - width) // 2
    cells = [(i, (lo, lo + PLAN["crop"])) for i, lo in zip(ids, lows, strict=True)]
    keys = sorted({k for _, box in cells for k in coords(box)})
    if obj == "1447" and max((k[0] + 1) * 128 for k in keys) > 16198:
        raise ValueError("reserved CT chunk")
    specs = {
        k: {
            "scroll": obj,
            "index": k,
            "ct_sha256": manifest["chunks"]["/".join(map(str, k))],
        }
        for k in keys
    }
    return centres, cells, specs


def acquire(specs, workers):
    def get(s):
        obj, idx = s["scroll"], s["index"]
        url = volume(obj) + "/0/" + "/".join(map(str, idx))
        fetch(url, chunk_path(obj, idx), s["ct_sha256"])

    with ThreadPoolExecutor(workers) as pool:
        jobs = [pool.submit(get, s) for s in specs.values()]
        for n, job in enumerate(as_completed(jobs), 1):
            job.result()
            if n % 50 == 0 or n == len(jobs):
                print(n, "/", len(jobs), "verified blocks", flush=True)


def build():
    from gap_sampling import gap_mask, triples

    if digest(POINTS) != PLAN["points_sha256"]:
        raise ValueError("expected the unmodified v0.6 shared label table")
    specs, sums = training(), published()
    with np.load(POINTS) as f:
        d = dict(f)
    if d["site"].tolist() != list(specs):
        raise ValueError("training site order mismatch")
    rng = np.random.default_rng(PLAN["selection_seed"])
    rows, data = [], defaultdict(list)
    offsets, extra_offsets = [0], [0]
    for s, a, b in zip(
        specs.values(), d["offsets"][:-1], d["offsets"][1:], strict=True
    ):
        if EXCLUDE in s["segments"]:
            raise ValueError(f"protected training segment: {s['site']}")
        origin = np.array(s["index"], "i4") * 128
        xyz = d["zyx"][a:b]
        v = np.rint(xyz).astype("i4") - origin
        key = np.ravel_multi_index(v.T, (128,) * 3)
        _, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
        keep = counts[inverse] == 1
        xyz, v = xyz[keep], v[keep]
        ids, y = d["point_id"][a:b][keep], d["registered"][a:b][keep]
        with np.load(verified(sample_path(s), sums)) as f:
            anchors = f["xyz"][:, ::-1]
            normals = f["normal"][ids, ::-1]
            segments = f["segment"][ids]
            np.testing.assert_array_equal(xyz, anchors[ids] + origin.astype("f4"))
            np.testing.assert_array_equal(y, f["y"][ids])
        ct = block(s)
        parent, voxels, gray, step = triples(ct, xyz, normals, y, anchors, origin, rng)
        blind_ok = gap_mask(ct, voxels[:, 0], anchors)
        for k, column in {
            "point_id": ids,
            "points_zyx": xyz,
            "voxel_zyx": v.astype("u1"),
            "ink": y,
            "normals_zyx": normals,
            "segment": segments,
            "extra_parent": parent.astype("i4") + offsets[-1],
            "extra_voxel_zyx": voxels,
            "extra_gray": gray,
            "step": step,
        }.items():
            data[k].append(column)
        offsets.append(offsets[-1] + len(ids))
        extra_offsets.append(extra_offsets[-1] + len(step))
        flat = np.ravel_multi_index(voxels.transpose(2, 0, 1), (128,) * 3)
        rows.append(
            {
                "site": s["site"],
                "scroll": "PHerc" + s["scroll"],
                "volume_id": SCANS[s["scroll"]][:14],
                **{
                    f"{axis}{end}": int(o) + 128 * end
                    for end in (0, 1)
                    for axis, o in zip("zyx", origin, strict=True)
                },
                "points": len(ids),
                "ink": int(y.sum()),
                "excluded_collisions": int((~keep).sum()),
                "extras_per_arm": len(step),
                "blind_failed_screen": int((~blind_ok).sum()),
                "blind_center_over_80": int((gray[:, 0] > 80).sum()),
                "cells": len(np.unique(voxels[:, 0] // PLAN["cell"], axis=0)),
                "blind_ink_overlap": len(np.intersect1d(flat[:, 0], flat[:, 2])),
                "blind_blank_overlap": len(np.intersect1d(flat[:, 0], flat[:, 1])),
                "ct_sha256": s["ct_sha256"],
            }
        )
    totals = {
        k: sum(r[k] for r in rows)
        for k in (
            "points",
            "ink",
            "excluded_collisions",
            "extras_per_arm",
            "cells",
            "blind_ink_overlap",
            "blind_blank_overlap",
        )
    }
    if (totals["points"], totals["ink"]) != (1056347, 202038):
        raise ValueError("unexpected common support")
    HOME.mkdir(parents=True, exist_ok=True)
    tmp = TARGETS.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        site=d["site"],
        offsets=np.asarray(offsets, "i4"),
        extra_offsets=np.asarray(extra_offsets, "i4"),
        **{k: np.concatenate(v) for k, v in data.items()},
    )
    tmp.replace(TARGETS)
    write_csv("gap-support.csv", rows)
    write_json(
        MANIFEST,
        {
            "protocol_sha256": digest(PROTOCOL),
            "targets_sha256": digest(TARGETS),
            "sites": len(rows),
            "extra_sites": sum(r["extras_per_arm"] > 0 for r in rows),
            **totals,
        },
    )
    print(totals)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build", "train", *SCROLLS))
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if args.action == "build":
        build()
    else:
        specs = training() if args.action == "train" else evaluation(args.action)[2]
        acquire(specs, args.workers)


if __name__ == "__main__":
    main()
