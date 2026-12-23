"""Cut every unchecked public PHercParis4 patch.

Writes numbered NPZ parts, two arrays per patch: `<name>` with H x W piece numbers and `<name>/xyz` with
the untouched float32 coordinates of every vertex that has one, row by row. A JSON line per patch gives
the SHA-256 of the files it was made from. Can be stopped and started again.
"""

import argparse
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from bridge import HOME
from fit_pieces import clean
from fit_window import pull
from piece_io import coordinates
from pieces import footprint, quad_mask
from slip_field import lasagna
from sources import digest

FILES = ("x.tif", "y.tif", "z.tif", "mask.tif")
BATCH = 400


def order(index):
    """Names sorted so that neighbours come together and share downloads."""
    rows = [json.loads(line) for line in index.open()]
    middle = {r["name"]: np.mean(r["bbox"], 0) // 1024 for r in rows if r["bbox"]}
    return sorted(middle, key=lambda k: (*middle[k][::-1], k))


def main(index, out, have):
    names = order(index)
    out.mkdir(parents=True, exist_ok=True)
    print(len(names), "patches", flush=True)
    for part in range(0, len(names), BATCH):
        target = out / f"labels-{part // BATCH:03}.npz"
        if target.exists():
            continue
        start, now, temp = time.time(), names[part : part + BATCH], out / "source"
        shutil.rmtree(temp, ignore_errors=True)
        for n in now:
            if have and (have / n / "z.tif").exists():
                shutil.copytree(have / n, temp / n)
            else:
                (temp / n).mkdir(parents=True)
        with ThreadPoolExecutor(12) as pool:
            list(
                pool.map(
                    pull,
                    [
                        (temp / n, f)
                        for n in now
                        for f in FILES
                        if not (temp / n / f).exists()
                    ],
                )
            )
        grids = {
            n: coordinates(temp / n, (temp / n / "mask.tif").exists()) for n in now
        }
        before = {k: set((HOME / k).glob("*.npy")) for k in ("orientation", "density")}
        rows, labels = [], {}
        for name, xyz, normals, rho in lasagna(grids):
            pieces = clean(xyz, normals, rho)
            top = int(pieces.max())
            labels[name] = pieces.astype(np.uint8 if top < 256 else np.uint16)
            labels[name + "/xyz"] = xyz[pieces > 0].astype("f4")
            size = np.bincount(np.where(quad_mask(pieces), pieces[:-1, :-1], 0).ravel())
            z = xyz[..., 2][pieces > 0]
            rows.append(
                {
                    "name": name,
                    "sha256": {
                        f: digest(temp / name / f)
                        for f in FILES
                        if (temp / name / f).exists()
                    },
                    "quads": int(quad_mask(footprint(xyz)).sum()),
                    "pieces": size[1:].tolist(),
                    "z": [round(float(z.min())), round(float(z.max()))]
                    if len(z)
                    else None,
                }
            )
        for k, old in before.items():
            for p in set((HOME / k).glob("*.npy")) - old:
                p.unlink()
        half = target.with_suffix(".part.npz")
        np.savez_compressed(half, **labels)
        (out / f"labels-{part // BATCH:03}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )
        half.rename(target)
        shutil.rmtree(temp)
        kept, quads = sum(sum(r["pieces"]) for r in rows), sum(r["quads"] for r in rows)
        print(
            time.strftime("%H:%M"), part + len(now), "of", len(names),
            f"{sum(len(r['pieces']) for r in rows)} pieces, {kept / quads:.2f} of the area, {time.time() - start:.0f} s",
            flush=True,
        )  # fmt: skip


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("index", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--have", type=Path, help="folder of patches already downloaded")
    a = cli.parse_args()
    main(a.index, a.out, a.have)
