"""Health of the auto-grown PHercParis4 traces that people checked and kept, next to those nobody has checked."""

import argparse
import csv
import itertools
import json
import tempfile
from pathlib import Path

import numpy as np

import clean_all
from health import HEALTHY

QUAD = 400 * 9.6e-4**2  # cm2
SIZES = (0, 0.2, 0.5, 1, 3, np.inf)  # cm2


def cut(checked, pool):
    """Run the cutter over every checked trace whose name says it was grown automatically."""
    with tempfile.TemporaryDirectory() as temp:
        have = Path(temp) / "have"
        have.mkdir()
        for folder in checked:
            for trace in folder.glob("auto_grown*"):
                if not (have / trace.name).exists():
                    (have / trace.name).symlink_to(trace.resolve())
        index = Path(temp) / "index.jsonl"
        index.write_text(
            "".join(
                json.dumps(
                    {
                        "name": p.name,
                        "bbox": json.loads((p / "meta.json").read_text())["bbox"],
                    }
                )
                + "\n"
                for p in sorted(have.iterdir())
            )
        )
        clean_all.pull = lambda job: None  # an unchecked trace may have the same name
        clean_all.main(index, pool, have)


def shares(health):
    return {
        "traces": len(health),
        "healthy": float(np.mean(health >= HEALTHY)),
        "below 0.5": float(np.mean(health < 0.5)),
    }


def main(checked, pool, list_, out):
    if checked:
        cut(checked, pool)
    rows = [json.loads(x) for p in sorted(pool.glob("*.jsonl")) for x in p.open()]
    kept = {r["name"]: (sum(r["pieces"]), r["quads"]) for r in rows if r["quads"]}
    names = sorted(kept)
    mine = np.array([(kept[n][0] / kept[n][1], kept[n][1] * QUAD) for n in names])
    with list_.open() as f:
        unchecked = {r["trace"]: r for r in csv.DictReader(f)}
    theirs = np.array(
        [(float(r["health"]), float(r["area_cm2"])) for r in unchecked.values()]
    )
    trimmed = np.array(["_sel_" in n for n in names])
    result = {
        "checked and kept": shares(mine[:, 0]),
        "of these, trimmed by a person first": shares(mine[trimmed, 0]),
        "of these, kept whole": shares(mine[~trimmed, 0]),
        "unchecked": shares(theirs[:, 0]),
        "by_area_cm2": {
            f"{lo} to {hi}": {
                k: shares(v[(v[:, 1] >= lo) & (v[:, 1] < hi), 0])
                for k, v in (("checked and kept", mine), ("unchecked", theirs))
            }
            for lo, hi in itertools.pairwise(SIZES)
        },
    }
    print(json.dumps(result, indent=1))
    result["each"] = {n: round(float(h), 3) for n, h in zip(names, mine[:, 0])}
    out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pool", type=Path, help="folder for the cut traces")
    cli.add_argument("list_", metavar="list", type=Path, help="trace-health.csv")
    cli.add_argument("out", type=Path)
    cli.add_argument(
        "--checked", type=Path, nargs="*", help="verified_patches folders to cut first"
    )
    main(**vars(cli.parse_args()))
