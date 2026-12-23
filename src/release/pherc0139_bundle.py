"""The 37 published PHerc0139 windings as cut by clean_mesh.py, with the sheet every piece lies on.

`cut` holds the output folder of each winding, `maps` the NPZ files of wraps_check.py.
"""

import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import tifffile

ABOUT = """# PHerc0139, 37 published windings cut into pieces that stay on one sheet

Made with [OneSheet](https://github.com/praysimanjuntak/onesheet) v0.18.0 from the windings w023 to w059 of the
Vesuvius Challenge open data. {pieces:,} tifxyz pieces, {area:,.0f} cm2, in the voxels of scan 20250728140407
(9.4 microns). No vertex was moved. Use the pieces instead of the published windings, not both.

`pieces.csv` has one row per piece:

- `sheet`: 0 is the sheet most of the winding lies on, -1 the next one further in, 1 the next one further out.
- `share`: how much of the numbered part of the piece lies on that sheet.
- `numbered`: how much of the piece could be numbered at all.
- `row`, `column`: where the piece sat in the published grid.

To keep only the main sheet of every winding, take the rows with `sheet` 0 and a high `share`.

The sheet numbers come from AndreasHad's unrolling of the whole scroll (github.com/AndreasHad04/pherc139-unrolled,
v1.0, CC BY-NC 4.0). It was made automatically and can slip onto a neighbouring turn, so check before you rely on one
piece. By these numbers, 30.5% of random point pairs in the published windings lie on different sheets. In the
pieces it is 5.5%.

Windings: Vesuvius Challenge and contributors, terms at
https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/LICENSE.txt. Pieces and table: CC BY-NC 4.0.
"""
FIELDS = [
    "winding",
    "piece",
    "area_cm2",
    "sheet",
    "share",
    "numbered",
    "row",
    "column",
]


def rows(cut, maps):
    for folder in sorted(cut.glob("w0*")):
        with np.load(maps / f"{folder.name}.npz") as d:
            sheet = d["sheet"]
        value, count = np.unique(sheet[np.isfinite(sheet)], return_counts=True)
        sheet = sheet - value[count.argmax()]
        for piece in sorted(folder.glob("*/piece_*")):
            meta = json.loads((piece / "meta.json").read_text())
            row, column = meta["onesheet_origin_rc"]
            x = tifffile.imread(piece / "x.tif")
            own = sheet[row : row + x.shape[0], column : column + x.shape[1]][x > 0]
            seen = own[np.isfinite(own)]
            which, many = np.unique(seen, return_counts=True)
            on = ["", ""]
            if len(seen):
                on = [int(which[many.argmax()]), round(many.max() / many.sum(), 3)]
            facts = [
                folder.name,
                piece.name,
                round(meta["area_cm2"], 4),
                *on,
                round(len(seen) / len(own), 3),
                row,
                column,
            ]
            yield piece, dict(zip(FIELDS, facts))


def main(cut, maps, license_, out):
    table, sums = io.StringIO(), []
    writer = csv.DictWriter(table, FIELDS, lineterminator="\n")
    writer.writeheader()
    area = count = 0
    root = Path(out.stem)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:

        def add(name, data):
            info = zipfile.ZipInfo(str(root / name), (2026, 12, 24, 0, 0, 0))
            info.compress_type, info.external_attr = zipfile.ZIP_DEFLATED, 0o644 << 16
            z.writestr(info, data)
            sums.append(f"{hashlib.sha256(data).hexdigest()}  {name}\n")

        for piece, row in rows(cut, maps):
            writer.writerow(row)
            area, count = area + row["area_cm2"], count + 1
            for file in sorted(piece.iterdir()):
                add(f"{row['winding']}/{piece.name}/{file.name}", file.read_bytes())
        add("pieces.csv", table.getvalue().encode())
        add("README.md", ABOUT.format(pieces=count, area=area).encode())
        add("LICENSE", license_.read_bytes())
        z.writestr(
            str(root / "SHA256SUMS"), "".join(sorted(sums, key=lambda s: s[66:]))
        )
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    out.with_suffix(".zip.sha256").write_text(f"{digest}  {out.name}\n")
    print(count, "pieces", round(area), "cm2", out.stat().st_size, "bytes")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("cut", "maps", "license", "out"):
        cli.add_argument(name, type=Path)
    a = cli.parse_args()
    main(a.cut, a.maps, a.license, a.out)
