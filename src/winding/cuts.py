"""Apply precomputed OneSheet cuts to the exact public Paris4 input mesh."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import tifffile

from bridge import HOME
from slip import alarms
from sources import digest, fetch
from split_paths import emit

PACK = HOME / "cuts.npz"
INDEX = HOME / "cuts.json"
PATCHES = HOME / "switch/patches"
BASE = "https://huggingface.co/buckets/scrollprize/datasets/resolve/spiral/PHercParis4/unverified_patches/"


def patch(root, key, files):
    for name, sha in files.items():
        fetch(BASE + key + "/" + name, root / name, sha)
    xyz = np.stack(
        [tifffile.imread(root / (axis + ".tif")) for axis in "xyz"], axis=-1
    ).astype("f8")
    if "mask.tif" in files:
        mask = tifffile.imread(root / "mask.tif")
        if mask.ndim == 3:
            mask = mask[..., 0]
        h, w = xyz.shape[:2]
        if mask.shape[0] % h or mask.shape[1] % w:
            raise ValueError("mask is not aligned with mesh vertices")
        xyz[mask[:: mask.shape[0] // h, :: mask.shape[1] // w] == 0] = np.nan
    xyz[(xyz == -1).any(2) | (xyz <= 0).all(2) | ~np.isfinite(xyz).all(2)] = np.nan
    return xyz


def build():
    from slip_score import load

    bench, raw, scores = load()
    cfg = json.loads(Path(__file__).with_name("slip_followup.json").read_text())
    if hashlib.sha256(raw).hexdigest() != cfg["normals_sha256"]:
        raise ValueError("the orientation samples differ")
    threshold = json.loads(Path("results/slip-followup.json").read_text())["chosen"]
    index, arrays = {}, {}
    offset = 0
    for name, xyz in bench.geometry.items():
        folder = PATCHES / name
        files = {
            k: digest(folder / k)
            for k in ("x.tif", "y.tif", "z.tif", "mask.tif")
            if (folder / k).exists()
        }
        if not np.array_equal(xyz, patch(folder, name, files), equal_nan=True):
            raise ValueError("geometry differs from scorer")
        known = np.isfinite(xyz).all(2)
        count = int(known.sum())
        known[known] = raw[offset : offset + count].any(1)
        offset += count
        index[name] = files
        arrays[name + "_valid"] = known
        arrays[name + "_r"], arrays[name + "_c"] = scores[name]
    np.savez_compressed(PACK, **arrays)
    INDEX.write_text(
        json.dumps(
            {"threshold": threshold, "sha256": digest(PACK), "patches": index}, indent=1
        )
        + "\n"
    )


def read_scores(pack, key):
    return pack[key + "_valid"], (pack[key + "_r"], pack[key + "_c"])


def apply(name, dest):
    index = json.loads(INDEX.read_text())
    if name not in index["patches"]:
        raise ValueError("unknown patch; use an exact patch ID from cuts.json")
    if digest(PACK) != index["sha256"]:
        raise ValueError("score bundle checksum mismatch")
    xyz = patch(PATCHES / name, name, index["patches"][name])
    with np.load(PACK) as pack:
        valid, maps = read_scores(pack, name)
    emit(xyz, valid, maps, dest, index["threshold"])


def replay():
    index = json.loads(INDEX.read_text())
    if digest(PACK) != index["sha256"]:
        raise ValueError("score bundle checksum mismatch")
    markers = {}
    with np.load(PACK) as pack:
        for key, files in index["patches"].items():
            _, maps = read_scores(pack, key)
            xyz = patch(PATCHES / key, key, files)
            markers[key] = alarms(xyz, maps, index["threshold"]).tolist()
    output = HOME / "onesheet_alarms.json"
    output.write_text(json.dumps(markers, allow_nan=False) + "\n")
    print(
        f"{len(markers)} patches, {sum(map(len, markers.values()))} review markers: {output}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    cmd = commands.add_parser(
        "apply", help="fetch one source patch, then export separate strips"
    )
    cmd.add_argument("patch")
    cmd.add_argument("dest", type=Path)
    commands.add_parser(
        "replay",
        help="rebuild all markers from saved scores and the 237 public source patches",
    )
    commands.add_parser(
        "build", help="prepare a new pack from the full benchmark checkout"
    )
    args = parser.parse_args()
    if args.action == "apply":
        apply(args.patch, args.dest)
    elif args.action == "replay":
        replay()
    else:
        build()
