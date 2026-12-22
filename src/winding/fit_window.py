"""Write every unchecked public patch that crosses a z window, raw and cut, for a spiral fit.

`index` holds one {"name", "bbox"} JSON object per line, from each patch's meta.json. The arms are
folders of tifxyz patches made by one writer, so they differ only in where the patches are cut.
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from fit_pieces import clean, rejoined
from piece_io import BASE, coordinates, write_pieces
from pieces import footprint, quad_mask, tiled
from slip import confidence
from slip_field import lasagna
from sources import digest, session

ARMS = ("raw", "clean", "rejoined", "tiles")


def crossing(index, z0, z1):
    """Names of the patches reaching into the window, neighbours next to each other."""
    rows = [json.loads(line) for line in index.open()]
    rows = [
        r for r in rows if r["bbox"] and r["bbox"][1][2] >= z0 and r["bbox"][0][2] < z1
    ]
    middle = {r["name"]: np.mean(r["bbox"], 0) // 1024 for r in rows}
    return sorted(middle, key=lambda k: (*middle[k][:2], k))


def pull(job):
    """One coordinate file; patches without a mask answer 404."""
    folder, file = job
    path = folder / file
    if path.exists():
        return
    for wait in (2, 5, 15, 60, 120, 300, 300):
        try:
            r = session().get(BASE + folder.name + "/" + file, timeout=(10, 60))
            if r.status_code == 404 and file == "mask.tif":
                return
            if r.status_code == 200:
                part = path.with_suffix(".part")
                part.write_bytes(r.content)
                part.rename(path)
                return
        except OSError:
            pass
        time.sleep(wait)
    raise OSError(f"could not fetch {folder.name}/{file}")


def main(index, z0, z1, out, batch=400):
    names = crossing(index, z0, z1)
    print(len(names), "patches cross the window", flush=True)
    source, done = out / "source", out / "done.jsonl"
    seen = (
        {json.loads(line)["name"] for line in done.open()} if done.exists() else set()
    )
    names = [n for n in names if n not in seen]
    for arm in ARMS:
        (out / arm).mkdir(parents=True, exist_ok=True)
    for start in range(0, len(names), batch):
        now = names[start : start + batch]
        jobs = []
        for n in now:
            (source / n).mkdir(parents=True, exist_ok=True)
            jobs += [(source / n, f) for f in ("x.tif", "y.tif", "z.tif", "mask.tif")]
        with ThreadPoolExecutor(12) as pool:
            list(pool.map(pull, jobs))
        grids = {
            n: coordinates(source / n, (source / n / "mask.tif").exists()) for n in now
        }
        with done.open("a") as log:
            for name, xyz, normals, rho in lasagna(grids):
                base = footprint(xyz)
                row = {
                    "name": name,
                    "sha256": {
                        p.name: digest(p) for p in sorted((source / name).iterdir())
                    },
                }
                if (base & np.isfinite(normals).all(2) & np.isfinite(rho)).any():
                    spikes = confidence(xyz, normals)
                    made = {
                        "raw": base.astype(np.int32),
                        "clean": clean(xyz, normals, rho, spikes),
                        "rejoined": rejoined(xyz, normals, rho, spikes),
                        "tiles": tiled(base),
                    }
                    for arm, labels in made.items():
                        inside = np.unique(
                            labels[(xyz[..., 2] >= z0) & (xyz[..., 2] < z1)]
                        )
                        labels = np.where(np.isin(labels, inside), labels, 0)
                        row[arm] = [
                            int(np.unique(labels[labels > 0]).size),
                            int(quad_mask(labels).sum()),
                        ]
                        if not labels.any():
                            continue
                        folder = out / "part" / name
                        write_pieces(folder, name, xyz, labels)
                        for p in sorted(folder.iterdir()):
                            p.rename(out / arm / f"{name}-{p.stem}")
                        folder.rmdir()
                log.write(json.dumps(row) + "\n")
        print(time.strftime("%H:%M"), start + len(now), "of", len(names), flush=True)
    rows = [json.loads(line) for line in done.open()]
    for arm in ARMS:
        total = np.array([r[arm] for r in rows if arm in r]).sum(0)
        print(arm, total[0], "pieces,", total[1], "quads", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("index", type=Path)
    cli.add_argument("z", type=int, nargs=2)
    cli.add_argument("out", type=Path)
    a = cli.parse_args()
    main(a.index, *a.z, a.out)
