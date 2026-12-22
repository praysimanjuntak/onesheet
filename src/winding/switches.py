"""Mark where PHercParis4 meshes may jump to a neighbouring sheet. Moves and cuts nothing."""

import argparse
import json
from pathlib import Path

import numpy as np

from bridge import HOME
from piece_io import BASE, read_grid
from slip import kept_steps, ranked, tilt
from slip_field import lasagna
from sources import fetch
from strokes import document

CUTOFFS = json.loads(Path(__file__).with_name("step_protocol.json").read_text())[
    "cutoffs"
]
# Voxels per 20-voxel edge. The 237 tested Paris 4 meshes reach 1.1. A steady tilt between
# mesh and normals adds up like a jump, which is how this checker failed on PHerc0332.
TILT = 1.5


def mesh(source):
    """A local tifxyz folder, or the ID of a public unverified PHercParis4 patch."""
    folder = Path(source)
    if not folder.is_dir():
        if folder.name != source:
            raise SystemExit(f"no such mesh folder: {source}")
        folder = HOME / "meshes" / source
        for name in ("meta.json", "x.tif", "y.tif", "z.tif", "mask.tif"):
            fetch(BASE + source + "/" + name, folder / name)
    return folder.name, read_grid(folder, rewrite=False)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", nargs="+", help="tifxyz folder or public patch ID")
    cli.add_argument("dest", type=Path, help="new output directory")
    args = cli.parse_args()
    if args.dest.exists():
        cli.error("output directory already exists")
    grids = dict(map(mesh, args.source))
    if len(grids) != len(args.source):
        cli.error("mesh names must differ")
    found = {k: {} for k in CUTOFFS}
    points = {}
    print("strict  review  strongest  checked  tilt  mesh")
    for name, xyz, normals, sheets in lasagna(grids):
        known = np.isfinite(xyz).all(2)
        seen = known & np.isfinite(sheets) & np.isfinite(normals).all(2)
        lean = tilt(xyz, normals) if seen.any() else np.nan
        if not lean <= TILT:
            print(
                f"no verdict: the normals do not match this mesh ({lean:.1f})  {name}"
            )
            continue
        marks, score, _ = ranked(
            xyz, kept_steps(xyz, normals, sheets), min(CUTOFFS.values())
        )
        for tier, cutoff in CUTOFFS.items():
            found[tier][name] = marks[score >= cutoff].tolist()
        # One point per collection: markers must never read as a same-winding strip.
        points[name] = document(
            [
                (f"{'strict' if s >= CUTOFFS['strict'] else 'review'} {s:.1f}", p[None])
                for p, s in zip(marks, score)
            ]
        )
        print(
            f"{len(found['strict'][name]):6} {len(marks):7} "
            f"{score[0] if len(score) else 0:10.1f} {seen.sum() / known.sum():8.0%} "
            f"{lean:5.2f}  {name}"
        )
    args.dest.mkdir(parents=True)
    for name, doc in points.items():
        (args.dest / f"{name}.points.json").write_text(json.dumps(doc) + "\n")
    for tier, markers in found.items():
        (args.dest / f"alarms-{tier}.json").write_text(json.dumps(markers) + "\n")


if __name__ == "__main__":
    main()
