"""Write the pieces clean_all.py stored that reach into a z window as tifxyz folders for a spiral fit."""

import argparse
import json
from pathlib import Path

import numpy as np

from fit_window import write_inside


def main(pool, z0, z1, out):
    out.mkdir(parents=True)
    total = np.zeros(2, int)
    for index in sorted(pool.glob("labels-*.jsonl")):
        rows = [json.loads(line) for line in index.open()]
        # The index holds whole slices; write_inside checks the exact ones.
        names = [
            r["name"]
            for r in rows
            if r["z"] and r["z"][1] > z0 - 1 and r["z"][0] < z1 + 1
        ]
        if not names:
            continue
        with np.load(index.with_suffix(".npz")) as part:
            for name in names:
                labels = part[name].astype(np.int32)
                xyz = np.full((*labels.shape, 3), np.nan)
                xyz[labels > 0] = part[name + "/xyz"]
                total += write_inside(out, name, xyz, labels, z0, z1)
    pieces, quads = total
    print(f"{pieces} pieces, {quads * 400 * 9.6e-4**2:.0f} cm2, in {out}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pool", type=Path, help="folder with the labels-*.npz files")
    cli.add_argument("z", type=int, nargs=2, help="first and last slice, level 2")
    cli.add_argument("out", type=Path, help="new folder")
    a = cli.parse_args()
    main(a.pool, *a.z, a.out)
