"""Prepare matched training crops and every labeled test pixel, without scoring."""

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

from blocks import classes
from controls import CASES, HF1447, get_control
from sources import ROOT, S3, TRAIN, digest, fetch, session

HOME = ROOT / "v3"
PLAN = json.loads(Path(__file__).with_name("v3_protocol.json").read_text())
VOL = {
    "0841": "9.366um-1.2m-113keV-volume-20250821151531.zarr",
    "0343P": "8.64um-1.2m-116keV-volume-20250521134555.zarr",
}
P = 384
C = 128


def paired(sid, sha):
    path = ROOT / "canvases" / f"{sid}.png"
    if digest(path) != sha:
        raise ValueError(f"native mask checksum: {sid}")
    # The largest checksum-verified native PNG exceeds Pillow's limit.
    limit = Image.MAX_IMAGE_PIXELS
    try:
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(path) as im:
            new = np.asarray(im)
    finally:
        Image.MAX_IMAGE_PIXELS = limit
    old = classes(sid)
    if old.shape != new.shape:
        raise ValueError(sid)
    before = np.empty_like(old)
    for y in range(0, len(old), P):
        a = old[y : y + P]
        a = np.where(new[y : y + P] != 0, a, 0)
        if np.any(a == 2) or np.any((a != 0) != (new[y : y + P] != 0)):
            raise ValueError(f"unmatched old supervision: {sid}")
        before[y : y + P] = (a + 1) // 2
    return before, new


def choose(rows):
    rng = np.random.default_rng(PLAN["tile_seed"])
    pool = {"PHerc" + obj: [] for obj in TRAIN}
    for sid, r in rows.items():
        old, new = paired(sid, r["sha256"])
        for y in range(0, len(new) - P + 1, P):
            for x in range(0, new.shape[1] - P + 1, P):
                a, b = (m[y : y + P, x : x + P] for m in (old, new))
                valid = int(np.count_nonzero(b))
                if valid < 72000:
                    continue
                pos = [int(np.count_nonzero(t == 2)) for t in (a, b)]
                if 6000 <= sum(pos) <= 162000:
                    pool[r["scroll"]].append(
                        {
                            "sid": sid,
                            "scroll": r["scroll"],
                            "y": y,
                            "x": x,
                            "n": valid,
                            "ink": pos,
                            "changed": int(np.count_nonzero(a != b)),
                        }
                    )
        del old, new
    chosen = []
    for group in pool.values():
        if len(group) < 128:
            raise ValueError("not enough labeled tiles")
        rng.shuffle(group)
        chosen += group[:64] + sorted(group[64:], key=lambda t: -t["changed"])[:64]
    return sorted(chosen, key=lambda t: (t["sid"], t["y"], t["x"]))


def surface(url, shape):
    base = url + "/0/"
    res = session().get(base + ".zarray", timeout=45)
    res.raise_for_status()
    meta = res.json()
    expected = {
        "zarr_format": 2,
        "shape": list(shape),
        "chunks": [shape[0], C, C],
        "dtype": "|u1",
        "compressor": None,
        "filters": None,
        "order": "C",
        "fill_value": 0,
        "dimension_separator": "/",
    }
    if any(meta[k] != v for k, v in expected.items()):
        raise ValueError((base, meta))
    return base + "0/"


def slab(job):
    base, y, x, z0, dest = job
    depth = len(dest)
    start, end = z0 * C * C, (z0 + depth) * C * C - 1
    url = f"{base}{y}/{x}"
    res = session().get(
        url, headers={"Range": f"bytes={start}-{end}"}, timeout=(10, 75)
    )
    if res.status_code == 404:  # unallocated Zarr chunk, metadata specifies fill zero
        dest.fill(0)
        return
    res.raise_for_status()
    if res.status_code != 206 or not res.headers["Content-Range"].startswith(
        f"bytes {start}-{end}/"
    ):
        raise ValueError(f"unexpected byte range: {url}")
    dest[:] = np.frombuffer(res.content, np.uint8).reshape(depth, C, C)[
        :, : dest.shape[1], : dest.shape[2]
    ]


def fill(pool, base, data, top, left, z0):
    if top % C or left % C:
        raise ValueError("unaligned chunk")
    jobs = (
        (base, (top + y) // C, (left + x) // C, z0, data[:, y : y + C, x : x + C])
        for y in range(0, data.shape[1], C)
        for x in range(0, data.shape[2], C)
    )
    list(pool.map(slab, jobs))


def train(pool):
    with (ROOT / "canvases/canvases.csv").open() as f:
        rows = {r["sid"]: r for r in csv.DictReader(f)}
    crops = HOME / "crops"
    if crops.exists():
        tiles = json.loads((crops / "tiles.json").read_text())
    else:
        tiles = choose(rows)
    print(
        "selected",
        len(tiles),
        "tiles",
        sum(t["n"] for t in tiles),
        "supervised",
        sum(t["changed"] for t in tiles),
        "changed",
        flush=True,
    )
    out = HOME / "train"
    out.mkdir(exist_ok=True)
    # Each segment is reusable on restart. No patch is committed until every chunk arrives.
    for sid in sorted({t["sid"] for t in tiles}):
        r = rows[sid]
        selected = [t for t in tiles if t["sid"] == sid]
        name = out / f"{sid}.npy"
        if not name.exists():
            base = surface(r["source"], tuple(map(int, r["canvas"].split("x"))))
            data = np.empty((len(selected), 23, P, P), np.uint8)
            if crops.exists():
                data[:, 21:] = np.load(crops / name.name, mmap_mode="r")
            else:
                old, new = paired(sid, r["sha256"])
                for i, t in enumerate(selected):
                    y, x = t["y"], t["x"]
                    data[i, 21] = old[y : y + P, x : x + P]
                    data[i, 22] = new[y : y + P, x : x + P]
                del old, new
            jobs = (
                (
                    base,
                    t["y"] // C + i,
                    t["x"] // C + j,
                    int(r["plane"]) - 10,
                    a[:21, i * C : (i + 1) * C, j * C : (j + 1) * C],
                )
                for t, a in zip(selected, data, strict=True)
                for i, j in np.ndindex(3, 3)
            )
            list(pool.map(slab, jobs))
            np.save(out / "partial.npy", data)
            (out / "partial.npy").replace(name)
            del data
        data = np.load(name, mmap_mode="r")
        if len(data) != len(selected):
            raise ValueError(f"stale tile selection: {name}")
        for i, (t, a) in enumerate(zip(selected, data, strict=True)):
            if (
                np.count_nonzero(a[22]) != t["n"]
                or np.count_nonzero(a[21] != a[22]) != t["changed"]
                or not np.array_equal(a[21] > 0, a[22] > 0)
                or not a[10].any()
            ):
                raise ValueError(t)
            t["index"] = i
        print(sid, len(data), flush=True)
    (out / "tiles.json").write_text(json.dumps(tiles, indent=1) + "\n")
    manifest(out)


def positions(n):
    return sorted(set(range(0, n - P + 1, P // 2)) | {n - P})


def domain(valid):
    # Same neighbors, including end-flush tiles, as full-page inference.
    coords = [
        (y, x)
        for y in positions(valid.shape[0])
        for x in positions(valid.shape[1])
        if valid[y : y + P, x : x + P].any()
    ]
    lo = np.min(coords, 0) // C * C
    hi = np.max(coords, 0) + P
    return lo, hi, (np.asarray(coords) - lo).tolist()


def test(pool):
    out = HOME / "test"
    out.mkdir(exist_ok=True)
    hf = HOME / "hf"
    sums = fetch(HF1447 + "SHA256SUMS", hf / "SHA256SUMS")
    hashes = {k: v for v, k in (l.split() for l in sums.read_text().splitlines())}
    cases = []
    for obj, names in CASES.items():
        for name in names:
            sid = name[:14]
            _, _, valid, ink, meta = get_control(obj, name)
            lo, hi, tiles = domain(valid)
            box = tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
            labels = valid[box].astype("u1") + ink[box]
            if np.count_nonzero(labels) != valid.sum():
                raise ValueError(name)
            np.save(out / f"{sid}-labels.npy", labels)
            path = out / f"{sid}.npy"
            url = (
                HF1447 + name + "/layers/"
                if obj == "1447"
                else f"{S3}PHerc{obj}/segments/{name}/surface-volumes/{VOL[obj]}"
            )
            if not path.exists():
                arr = np.empty((17, *labels.shape), np.uint8)
                if obj == "1447":
                    for k, layer in enumerate(range(20, 3, -1)):
                        key = f"{name}/layers/{layer:02d}.tif"
                        frame = tifffile.imread(
                            fetch(HF1447 + key, hf / key, hashes[key])
                        )
                        if frame.dtype != np.uint8 or frame.shape != valid.shape:
                            raise ValueError(key)
                        arr[k] = frame[box]
                else:
                    d = 28 if obj == "0841" else 31
                    base = surface(url, (d, *valid.shape))
                    fill(pool, base, arr, *lo, d // 2 - 8)
                if not arr[8].any():
                    raise ValueError(name)
                np.save(out / "partial.npy", arr)
                (out / "partial.npy").replace(path)
                del arr
            cases.append(
                {
                    "sid": sid,
                    "scroll": obj,
                    "source": url,
                    "segment": name,
                    "labels": meta["labels"],
                    "origin": lo.tolist(),
                    "tiles": tiles,
                    "n": int(valid.sum()),
                    "ink": int(ink.sum()),
                    "shape": list(labels.shape),
                }
            )
            print(sid, labels.shape, len(tiles), int(valid.sum()), flush=True)
    (out / "cases.json").write_text(json.dumps(cases, indent=1) + "\n")
    manifest(out)


def manifest(out):
    paths = sorted(p for p in out.iterdir() if p.suffix in (".npy", ".json"))
    body = "".join(f"{digest(p)}  {p.name}\n" for p in paths)
    expected = HOME / "crops" / f"{out.name}.sha256"
    if expected.exists() and expected.read_text() != body:
        raise ValueError(f"{out.name} tiles differ from the released reader inputs")
    (out / "SHA256SUMS").write_text(body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["train", "test", "base"])
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    HOME.mkdir(exist_ok=True, parents=True)
    if args.split == "base":
        fetch(PLAN["base"], HOME / "base.pth", PLAN["sha256"])
    else:
        with ThreadPoolExecutor(args.workers) as pool:
            (train if args.split == "train" else test)(pool)
