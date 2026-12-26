"""dev.py PART PARTS: from every start in the coarse scan of PHerc0139 one surface by follow_sheet.py (v0.21) and one by
AnonymousCat's surface.py (Papyrus Ridge, 554d9be, MIT), kept side by side with the fibre. Only for choosing a rule."""
import csv, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path.home() / "Documents/postel/onesheet_fit/cat40"
sys.path[:0] = [str(HERE / "tool"), str(HERE / "ridge/continuation/contact139")]
import follow_fibres as ff, follow_sheet as fs
import surface
from contact_ct import BLOCK, blocks, box, read_remote

V = "https://vesuvius-challenge-open-data.s3.dualstack.us-east-1.amazonaws.com/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr"
FIB = HERE.parent / "fib"


def crop(seed, level, pool, normal=None):
    """His crop, but of the finest level only the blocks within 100 voxels of the plane at the start."""
    lo, hi = box(seed, level)
    arr = np.zeros(hi - lo + 1, "u1")
    todo = list(blocks(lo, hi, level))
    if normal is not None:
        near = lambda o: abs(((o + 63.5)[::-1] - seed) @ normal) - 64 * np.abs(normal).sum() <= 100
        todo = [t for t in todo if near(t[1])]

    def fetch(item):
        for attempt in range(6):
            try:
                return item[1], read_remote(item[0])
            except OSError:
                time.sleep(2**attempt)
        raise OSError(item[0])

    for origin, data in pool.map(fetch, todo):
        cube = np.frombuffer(data, "u1").reshape((BLOCK,) * 3)
        a, b = np.maximum(lo, origin), np.minimum(hi + 1, origin + BLOCK)
        arr[tuple(map(slice, a - lo, b - lo))] = cube[tuple(map(slice, a - origin, b - origin))]
    return (arr, lo, 2**level), len(todo)


if __name__ == "__main__":
    part, parts = map(int, sys.argv[1:3])
    (HERE / "dev").mkdir(exist_ok=True)
    volume = fs.Volume(V, 0)
    rows = list(csv.DictReader(open(FIB / "starts-coarse0139.csv")))
    with ThreadPoolExecutor(8) as pool:
        for i, r in list(enumerate(rows))[part::parts][:: -1 if len(sys.argv) > 3 else 1]:  # a third word: from the end
            out = HERE / f"dev/{i:02d}.npz"
            if out.exists():
                continue
            t = time.time()
            points = ff.path(FIB / "coarse0139" / r["fibre"], 1)
            at = round(float(r["along"]))
            start = points[at]
            place, known, agree = fs.sheet(volume, start)
            t1 = time.time()
            seed = np.rint(start[::-1]).astype(int)
            coarse, _ = crop(seed, 1, pool)
            frame, _ = surface.seed_frame(coarse[0], (seed[::-1] - 0.5) / 2 - coarse[1])
            fine, n = crop(seed, 0, pool, frame[2])
            t2 = time.time()
            his, info = surface.model(seed, coarse, fine)
            steps = int(ff.FARTHEST * 1000 / 9.362) + 1
            np.savez(out, ours=place.astype("f4"), known=known, his=his, seed=seed, start=start, agree=agree(1000 / 9.362), change=info["change90_vox"],
                     ahead=points[at:][:steps], back=points[: at + 1][::-1][:steps], kind=r["kind"], fibre=r["fibre"])
            print(i, r["kind"], f"ours {t1 - t:.0f} s, his CT {t2 - t1:.0f} s ({n} blocks), his fit {time.time() - t2:.0f} s", flush=True)
