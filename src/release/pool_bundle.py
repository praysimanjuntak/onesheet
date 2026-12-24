"""Every unchecked PHercParis4 trace, cut by clean_all.py, as one download. fit_pool.py writes a z window of it as tifxyz."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

ABOUT = """# PHercParis4: every unchecked trace, cut into pieces that stay on one sheet

Made with [OneSheet](https://github.com/praysimanjuntak/onesheet) from the {traces:,} auto-grown traces of the Vesuvius
Challenge open data that nobody has checked. {pieces:,} pieces, {kept:,.0f} of {area:,.0f} cm2. Coordinates are the
published ones, in 9.6-micron voxels (level 2) of scan 20260411134726. No vertex was moved. Use the pieces instead of
the published traces, not both.

To write the pieces of slices 9900 to 10900 as tifxyz folders for the spiral fitter, unzip this file into the
[onesheet-clean](https://github.com/praysimanjuntak/onesheet/releases) kit and run there:

    uv run --frozen fit_pool.py onesheet-paris4 9900 10900 patches

`labels-*.npz` holds two arrays per trace: `<name>` with the piece number of every vertex (0 is cut away) and
`<name>/xyz` with the coordinates of the vertices that have one, row by row. `labels-*.jsonl` holds one line per trace:
the SHA-256 of the files it was made from, its size in quads (20 x 20 voxels), the quads of every piece, and its slices.

These pieces are cleaner than the traces, but nobody has checked them. That they make a spiral fit better than the uncut
traces do is not proven. The numbers:
https://github.com/praysimanjuntak/onesheet/blob/main/docs/unwrapping.md#how-clean-are-the-pieces

A trace of which OneSheet keeps 80% or more can also be used whole. Which ones those are:
https://github.com/praysimanjuntak/onesheet/blob/main/docs/unwrapping.md#which-unchecked-traces-are-healthy

Traces: Vesuvius Challenge and contributors, terms at
https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/LICENSE.txt. Pieces: CC BY-NC 4.0.
"""
QUAD = 400 * 9.6e-4**2  # cm2


def main(pool, license_, out):
    parts = sorted(pool.glob("labels-*.npz"))
    rows = [
        json.loads(line) for part in parts for line in part.with_suffix(".jsonl").open()
    ]
    about = ABOUT.format(
        traces=len(rows),
        pieces=sum(len(r["pieces"]) for r in rows),
        kept=QUAD * sum(sum(r["pieces"]) for r in rows),
        area=QUAD * sum(r["quads"] for r in rows),
    )
    files = {"README.md": about.encode(), "LICENSE": license_.read_bytes()}
    for part in parts:
        for path in (part, part.with_suffix(".jsonl")):
            files[path.name] = path.read_bytes()
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n"
        for name, data in sorted(files.items())
    ).encode()
    with zipfile.ZipFile(out, "w") as z:
        for name, data in files.items():
            info = zipfile.ZipInfo(f"{out.stem}/{name}", (2026, 12, 24, 0, 0, 0))
            info.external_attr = 0o644 << 16
            if not name.endswith(".npz"):  # those are compressed already
                info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, data)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    out.with_suffix(".zip.sha256").write_text(f"{digest}  {out.name}\n")
    print(len(rows), "traces,", len(parts), "parts,", out.stat().st_size, "bytes")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pool", type=Path)
    cli.add_argument("license", type=Path)
    cli.add_argument("out", type=Path)
    a = cli.parse_args()
    main(a.pool, a.license, a.out)
