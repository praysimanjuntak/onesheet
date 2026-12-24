"""One line per unchecked PHercParis4 trace: how much of it the cutter keeps, from the pool that clean_all.py cut."""

import argparse
import csv
import json
from pathlib import Path

QUAD = 400 * 9.6e-4**2  # cm2


def main(pool, out):
    rows = [
        json.loads(line)
        for part in sorted(pool.glob("labels-*.jsonl"))
        for line in part.open()
    ]
    with out.open("w", newline="") as f:
        table = csv.writer(f, lineterminator="\n")
        table.writerow(("trace", "health", "area_cm2", "pieces", "z_first", "z_last"))
        for r in sorted(rows, key=lambda r: r["name"]):
            table.writerow(
                (
                    r["name"],
                    f"{sum(r['pieces']) / r['quads']:.3f}",
                    f"{r['quads'] * QUAD:.3f}",
                    sum(q > 0 for q in r["pieces"]),
                    *(r["z"] or ("", "")),  # slices of what is kept
                )
            )
    print(f"{len(rows):,} traces, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pool", type=Path, help="folder of labels-*.jsonl")
    cli.add_argument("out", type=Path)
    main(**vars(cli.parse_args()))
