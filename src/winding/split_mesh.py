"""Create separate, reviewable tifxyz fitting patches for PHercParis4, level 2 only."""

import argparse
import json
from pathlib import Path

import numpy as np

from bridge import HOME
from piece_io import patch, read_grid, write_pieces
from pieces import endpoints, footprint, quad_mask, restore, select
from slip import confidence
from slip_field import decode, field
from sources import digest

LABELS = HOME / "pieces.npz"
INDEX = HOME / "pieces.json"
RULE = (6, 16)
FLAGS = HOME / "piece-review.json"


def predict(xyz, valid, maps):
    available = footprint(xyz) & valid
    cores = select(available, endpoints(maps), *RULE)
    return restore(available, maps, cores, RULE[1])


def edge_maps(xyz, samples):
    finite = np.isfinite(xyz).all(-1)
    if samples.shape != (int(finite.sum()), 2):
        raise ValueError("Lasagna sample count differs from geometry")
    normals = np.full(xyz.shape, np.nan, "f4")
    normals[finite] = decode(samples)
    return np.isfinite(normals).all(-1), confidence(xyz, normals)


def from_archive(name):
    info = json.loads(INDEX.read_text())
    if name not in info["patches"]:
        raise ValueError("unknown patch; use an exact ID from pieces.json")
    if digest(LABELS) != info["sha256"]:
        raise ValueError("piece map checksum mismatch")
    item = info["patches"][name]
    folder = HOME / ("switch/patches" if item["cohort"] == "switch" else "other")
    xyz = patch(folder / name, name, item["files"])
    with np.load(LABELS) as labels:
        return xyz, labels[name]


def screen(labels, states, shortlist=False):
    """Post-score screen. A gap in the evidence is never a verified label."""
    if int(labels.max()) != len(states):
        raise ValueError("unexpected number of review states")
    keep = np.array(
        [False]
        + [
            s == "supported"
            if shortlist
            else s in {"supported", "development", "unresolved"}
            for s in states
        ]
    )
    return np.where(keep[labels], labels, 0)


def advice():
    print("Candidate crops only. Inspect in VC3D. Replace the source, never fit both.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="mode", required=True)
    pre = sub.add_parser(
        "apply", help="replay one packaged mask; fetch only the pinned source mesh"
    )
    pre.add_argument("name")
    shortlist = sub.add_parser(
        "shortlist",
        help="export only pieces with partial reviewed-chart support and no flagged contradiction",
    )
    local = sub.add_parser(
        "paris4",
        help="split one unannotated PHercParis4 L2 mesh; reads Lasagna byte ranges",
    )
    local.add_argument("source", type=Path)
    for parser in (pre, local, shortlist):
        parser.add_argument("dest", type=Path, help="new output directory")
    args = cli.parse_args()
    if args.dest.exists():
        cli.error("output directory already exists")
    if args.mode != "paris4":
        review = json.loads(FLAGS.read_text())
        if args.mode == "shortlist":
            args.dest.mkdir(parents=True)
            names = [k for k, v in review.items() if "supported" in v]
        else:
            names = [args.name]
        count = 0
        for name in names:
            xyz, labels = from_archive(name)
            states = review[name]
            selected = screen(labels, states, args.mode == "shortlist")
            dest = args.dest / name if args.mode == "shortlist" else args.dest
            n = write_pieces(dest, name, xyz, selected)
            count += n
            print(
                f"{name}: {n} exported; {states.count('conflict')} conflicts excluded; {states.count('supported')} have partial chart support"
            )
        print(f"{count} pieces exported.")
    else:
        name = args.source.name
        xyz = read_grid(args.source)
        if not footprint(xyz).any():
            cli.error("no valid quads after default erosion")
        valid, maps = edge_maps(xyz, field({name: xyz}))
        if not valid.any():
            cli.error("the PHercParis4 field does not cover this input")
        labels = predict(xyz, valid, maps)
        n = write_pieces(args.dest, name, xyz, labels)
        print(
            f"{name}: {n} unscreened pieces, {quad_mask(labels).sum()} retained quads."
        )
    advice()


if __name__ == "__main__":
    main()
