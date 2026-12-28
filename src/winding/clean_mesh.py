"""Cut traces into pieces clean enough to feed a spiral fit. Moves no vertex."""

import argparse
import io
import json
from pathlib import Path

import numpy as np
import tifffile

from fit_pieces import clean
from fit_window import pull
from piece_io import read_grid, write_pieces
from pieces import footprint, quad_mask
from slip import trusted
from slip_field import OPEN, SCANS, lasagna
from sources import session

FINE = {"PHerc0139": "20260102150214"}  # published in 2.4-micron voxels, 5 per vertex
# Scans whose traces fit after a move: Villa's registration of the fine scan to them, x y z in full-size voxels,
# PHerc0139/transforms/20260102150214-to-20250728140407-r2 in the open data bucket.
OTHER = {
    "20250728140407": np.array(
        [
            [
                -0.25693257557787896,
                -0.009821996036116065,
                0.00277797482155761,
                6680.130891981582,
            ],
            [
                0.00980728396579931,
                -0.2569443285740256,
                -0.0014022618095395009,
                6691.56194239951,
            ],
            [
                0.002829475473804913,
                -0.0012952030091215418,
                0.25711642044224525,
                622.3665747119849,
            ],
        ]
    )
}


def public(name, scroll):
    """A public mesh by its ID: an unchecked PHercParis4 patch or a PHerc0139 segment."""
    folder = SCANS[scroll][1] / "meshes" / name
    folder.mkdir(parents=True, exist_ok=True)
    if scroll == "PHercParis4":
        for file in ("meta.json", "x.tif", "y.tif", "z.tif", "mask.tif"):
            pull((folder, file))
        return read_grid(folder)
    inside = (
        f"{scroll}/segments/{name}/mesh/{name[:14]}-on-{FINE[scroll]}-2.399um.tifxyz/"
    )
    for file in ("meta.json", "x.tif", "y.tif", "z.tif"):
        if not (folder / file).exists():
            with session().get(OPEN + inside + file, timeout=(10, 180)) as r:
                if r.status_code == 404:
                    raise FileNotFoundError(name)
                r.raise_for_status()
                if file != "meta.json":
                    tifffile.imread(io.BytesIO(r.content))
                (folder / file).write_bytes(r.content)
    return read_grid(folder)


def mesh(source, scroll, own):
    """Its name and its vertices, one every 20 voxels of 9.6 microns. `own` keeps a trace of another scan."""
    folder = Path(source)
    if folder.is_dir():
        meta = json.loads((folder / "meta.json").read_text())
        if scroll in FINE and meta.get("volume") in OTHER:
            xyz, to_other = read_grid(folder, about=True), OTHER[meta["volume"]]
            own[folder.name] = xyz, {k: meta[k] for k in ("scale", "volume")}
            fine = (xyz - to_other[:, 3]) @ np.linalg.inv(to_other[:, :3]).T
            return folder.name, fine / 4
        xyz = read_grid(folder)
    elif folder.name == source:
        try:
            xyz = public(source, scroll)
        except FileNotFoundError:
            raise SystemExit(f"no public {scroll} mesh called {source}") from None
    else:
        raise SystemExit(f"no such mesh folder: {source}")
    # The recipe was tested with a vertex every 20 voxels of 9.6 microns.
    return folder.name, xyz[::4, ::4] / 4 if scroll in FINE else xyz


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", nargs="+", help="tifxyz folder or public mesh ID")
    cli.add_argument("dest", type=Path, help="new output directory")
    cli.add_argument("--scroll", choices=("PHercParis4", *FINE), default="PHercParis4")
    args = cli.parse_args()
    if args.dest.exists():
        cli.error("output directory already exists")
    own = {}
    grids = dict(mesh(s, args.scroll, own) for s in args.source)
    if len(grids) != len(args.source):
        cli.error("mesh names must differ")
    print("pieces  kept  mesh")
    for name, xyz, normals, sheets in lasagna(grids, args.scroll):
        judged = trusted(xyz, normals) & np.isfinite(sheets)
        if judged.sum() < 0.5 * np.isfinite(xyz).all(2).sum():
            print(f"refused: the public normals do not fit this mesh  {name}")
            if args.scroll in FINE and name not in own:
                scans = ", ".join(OTHER)
                print(f'  In voxels of another scan? "volume" in meta.json has to name it: {scans}')
            continue
        labels = clean(xyz, normals, sheets)
        area = quad_mask(footprint(xyz)).sum()
        source, scan = own.get(name, (xyz, {}))
        count = (
            write_pieces(args.dest / name, name, source, labels, **scan)
            if labels.any()
            else 0
        )
        print(f"{count:6} {quad_mask(labels).sum() / max(area, 1):5.0%}  {name}")
    print(
        "Coordinates: "
        + ("the voxels of your scan. " if own else "9.6-micron voxels (level 2). ")
        + "Fit the pieces instead of the source, never both."
    )


if __name__ == "__main__":
    main()
