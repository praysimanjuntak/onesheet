"""Pair original and registered Reader v2 labels on the published v0.4 anchors.

Original reads each source mask at floor(rc + 0.5); registered adds the published
integer canvas shift. Keeps every point supervised in both masks, no relabeling.
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import split74
from blocks import classes
from depth_rays import sample_path, sites
from pack import PACK
from score import write_csv
from sources import EXCLUDE, ROOT, digest

HOME = ROOT / "matched"
PLAN = json.loads(Path(__file__).with_name("matched_protocol.json").read_text())
CANVASES = ROOT / "canvases" / "canvases.csv"
INPUTS = {
    PACK
    / "SHA256SUMS": "2eeafc28e16d31ac484f65a3fbabc061bfb905469068181f568f813797acea3d",
    CANVASES: "ab7c7aaabbef3e8da9bbca26c47d07d393994e713933d339d90ba43a102abb17",
}
# Sites, shared points and changed labels on the public inputs.
EXPECTED = 327, 1056349, 4916
PER_CLASS = 128


def published():
    """Check the pinned tables; return release checksums keyed by path."""
    for path, expected in INPUTS.items():
        if digest(path) != expected:
            raise ValueError(f"not the pinned public input: {path}")
    lines = (PACK / "SHA256SUMS").read_text().splitlines()
    return {PACK / name: sha for sha, name in (s.split("  ", 1) for s in lines)}


def verified(path, sums):
    if digest(path) != sums[path]:
        raise ValueError(f"not the published file: {path}")
    return path


def load_anchors(rows, sums):
    """Published points per site, and the point IDs each segment owns."""
    anchors, owners = [], defaultdict(list)
    for j, r in enumerate(rows):
        if EXCLUDE in r["segments"]:
            raise ValueError(f"protected segment in {r['site']}")
        with np.load(verified(sample_path(r), sums)) as f:
            seg, y = f["segment"], f["y"]
            uv = np.floor(f["rc"] + 0.5).astype(int)
            zyx = f["xyz"][:, ::-1] + np.asarray(r["index"], "f4") * 128
        for i, sid in enumerate(r["segments"]):
            ids = np.flatnonzero(seg == i)
            if len(ids):
                owners[sid].append((j, ids))
        anchors.append((uv, y, zyx))
    return anchors, owners


def lookup(anchors, owners, shifts):
    """Mask values at uv and uv + (dy, dx); one decoded mask at a time."""
    raw = [np.zeros(len(y), "u1") for _, y, _ in anchors]
    moved = [np.zeros(len(y), "u1") for _, y, _ in anchors]
    for sid, parts in owners.items():
        mask = classes(sid)
        dy, dx = shifts[sid]
        for j, ids in parts:
            u, v = anchors[j][0][ids].T
            raw[j][ids] = mask[u, v]
            moved[j][ids] = mask[u + dy, v + dx]
        del mask
    return raw, moved


def choose(original, registered, rng):
    """Every changed label, plus up to 128 unchanged per class: blank, then ink."""
    changed = original != registered
    keep = changed.copy()
    for label in (0, 1):
        ids = np.flatnonzero(~changed & (original == label))
        if len(ids) > PER_CLASS:
            ids = rng.choice(ids, PER_CLASS, replace=False)
        keep[ids] = True
    return keep


def pair(r, anchor, raw, moved, rng):
    """One cube: shared support in point-ID order, its draw and summary."""
    _, y, zyx = anchor
    valid = (moved & 1) != 0
    np.testing.assert_array_equal(moved[valid] == 3, y[valid] == 1, err_msg=r["site"])
    ids = np.flatnonzero(valid & ((raw & 1) != 0))
    original = (raw[ids] == 3).astype("u1")
    registered = (moved[ids] == 3).astype("u1")
    selected = choose(original, registered, rng)
    n = np.bincount(2 * original + registered, minlength=4)
    record = {
        "site": r["site"],
        "scroll": "PHerc" + r["scroll"],
        "published": len(y),
        "original_supported": int(np.count_nonzero(raw & 1)),
        "registered_supported": int(valid.sum()),
        "shared": len(ids),
        "unchanged_blank": int(n[0]),
        "unchanged_ink": int(n[3]),
        "blank_to_ink": int(n[1]),
        "ink_to_blank": int(n[2]),
        "sampled": int(selected.sum()),
    }
    return record, (ids.astype("i4"), zyx[ids], original, registered, selected)


def main():
    sums = published()
    verified(PACK / "provenance.json", sums)
    rows = [
        r for r in sites() if r["split"] == "train" and r["site"] not in split74.EXCLUDE
    ]
    with CANVASES.open() as f:
        shifts = {r["sid"]: (int(r["dy"]), int(r["dx"])) for r in csv.DictReader(f)}
    anchors, owners = load_anchors(rows, sums)
    raw, moved = lookup(anchors, owners, shifts)
    rng = np.random.default_rng(PLAN["sample_seed"])
    records, columns = [], []
    for args in zip(rows, anchors, raw, moved, strict=True):
        record, column = pair(*args, rng)
        records.append(record)
        columns.append(column)
    point_id, zyx, original, registered, selected = (
        np.concatenate(c) for c in zip(*columns, strict=True)
    )
    changed = int(np.count_nonzero(original != registered))
    found = len(rows), len(point_id), changed
    if found != EXPECTED:
        raise ValueError(f"sites, shared, changed {found}; expected {EXPECTED}")
    HOME.mkdir(parents=True, exist_ok=True)
    tmp = HOME / "points.tmp.npz"
    np.savez_compressed(
        tmp,
        site=np.array([r["site"] for r in rows]),
        offsets=np.cumsum([0] + [rec["shared"] for rec in records], dtype="i4"),
        point_id=point_id,
        zyx=zyx,
        original=original,
        registered=registered,
        selected=selected,
    )
    tmp.replace(HOME / "points.npz")
    write_csv("matched-support.csv", records)
    print(*found, "sites, shared and changed points;", selected.sum(), "selected")


if __name__ == "__main__":
    main()
