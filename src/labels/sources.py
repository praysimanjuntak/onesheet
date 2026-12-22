"""Read public, pinned training inputs. No full CT downloads or private paths."""

import csv
import hashlib
import json
import re
import struct
import tarfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numcodecs
import numpy as np
import requests
import tifffile
from PIL import Image
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path("data")
SRC = ROOT / "sources"
S3 = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
READER = "https://huggingface.co/datasets/domenicor046/reader-v2-labels/resolve/112fe71eb71bcd382a793f61bb53ab4b18313b47/"
SCANS = {
    "0139": "20250728140407-9.362um-1.2m-113keV",
    "0009B": "20250521125136-8.640um-1.2m-116keV",
    "0500P2": "20250820143440-9.362um-1.2m-113keV",
    "0814": "20250804134230-9.362um-1.2m-113keV",
    "0841": "20250821151531-9.366um-1.2m-113keV",
    "1447": "20250521151220-8.640um-1.2m-116keV",
    "0343P": "20250521134555-8.640um-1.2m-116keV",
}
TRAIN = ("0139", "0009B", "0500P2", "0814")
EXCLUDE = "20250919130642"
_http = threading.local()


def session():
    if not hasattr(_http, "client"):
        _http.client = requests.Session()
        retry = Retry(
            total=3, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504]
        )
        _http.client.mount("https://", HTTPAdapter(max_retries=retry))
    return _http.client


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def guide(heading):
    """One section of docs/, with links that work from the root of a downloaded kit."""
    for path in sorted(Path("docs").glob("*.md")):
        _, found, rest = path.read_text().partition(f"\n## {heading}\n")
        if found:
            return re.sub(
                r"\]\((?:\.\./|\w+\.md(?=#))", "](", rest.split("\n## ", 1)[0]
            )
    raise KeyError(heading)


def fetch(url, dest, sha=None):
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with session().get(url, stream=True, timeout=(10, 90)) as res:
            res.raise_for_status()
            with tmp.open("wb") as f:
                for block in res.iter_content(1 << 20):
                    f.write(block)
            if (
                "Content-Length" in res.headers
                and "Content-Encoding" not in res.headers
                and tmp.stat().st_size != int(res.headers["Content-Length"])
            ):
                raise OSError(f"truncated {url}")
        if sha and digest(tmp) != sha:
            raise ValueError(f"checksum mismatch: {url}")
        tmp.replace(dest)
    elif sha and digest(dest) != sha:
        raise ValueError(f"checksum mismatch: {dest}")
    return dest


def volume(obj):
    return f"{S3}PHerc{obj}/volumes/{SCANS[obj]}-masked.zarr"


def verified_block(site):
    """Stream a published site; keep the CT in memory only for this block."""
    url = volume(site["scroll"]) + "/0/" + "/".join(map(str, site["index"]))
    response = session().get(url, timeout=(10, 60))
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != site["ct_sha256"]:
        raise ValueError(f"unexpected CT: {site['site']}")
    return np.frombuffer(response.content, "u1").reshape(128, 128, 128)


def chunk_path(obj, coord):
    return ROOT / "ct" / obj / ("_".join(map(str, coord)) + ".bin")


def chunk(obj, coord):
    name = "/".join(map(str, coord))
    path = chunk_path(obj, coord)
    fetch(f"{volume(obj)}/0/{name}", path)
    return np.memmap(path, mode="r", dtype=np.uint8, shape=(128,) * 3)


def segment(row):
    return row["segment"][:14]


def catalog():
    with (SRC / "manifest.csv").open() as f:
        return {
            segment(r): r
            for r in csv.DictReader(f)
            if r["object"] in TRAIN
            and (
                r["object"] != "0139"
                or r["segment"].split("-")[1][:4]
                in {"w025", "w026", "w027", "w028", "w031", "w032", "w033"}
            )
        }


def mesh_url(obj, folder):
    scan, um, *_ = SCANS[obj].split("-")
    if um == "8.640um":
        um = "8.64um"
    return f"{S3}PHerc{obj}/segments/{folder}/mesh/{folder[:14]}-on-{scan}-{um}.tifxyz/"


def fetch_mesh(base, folder):
    for name in ("meta.json", "x.tif", "y.tif", "z.tif"):
        fetch(base + name, folder / name)


def mesh(folder):
    return np.stack(
        [tifffile.imread(folder / f"{a}.tif") for a in "xyz"], axis=-1
    ).astype("f4", copy=False)


def acquire(row):
    obj, sid = row["object"], segment(row)
    folder = row["surface_volume_s3"].split("/")[2]
    out = SRC / sid
    base = mesh_url(obj, folder)
    fetch_mesh(base, out)
    # Read just the IFD of the fine-scan teacher. The distributed labels were
    # area-resized, not registered via the half-cell mesh transform.
    url = S3 + row["teacher_map_s3"]
    with session().get(url, headers={"Range": "bytes=0-32767"}, timeout=40) as res:
        res.raise_for_status()
        # Only width and height are inline. Tile offsets and byte counts can
        # extend beyond the range, so do not open it as a complete TIFF.
        header = res.content
        if header[:4] != b"II*\x00":
            raise ValueError(f"expected little-endian classic TIFF: {url}")
        (offset,) = struct.unpack_from("<I", header, 4)
        (size,) = struct.unpack_from("<H", header, offset)
        tags = {
            tag: value
            for tag, dtype, count, value in struct.iter_unpack(
                "<HHII", header[offset + 2 : offset + 2 + 12 * size]
            )
            if dtype == 4 and count == 1
        }
        fine = [tags[257], tags[256]]
    h, w = map(int, row["canvas_zyx"].split("x")[1:])
    with tifffile.TiffFile(out / "x.tif") as t:
        grid_shape = t.pages[0].shape
    scale = json.loads((out / "meta.json").read_text())["scale"]
    if not np.allclose(scale, 0.05) or (h, w) != tuple(20 * n for n in grid_shape):
        raise ValueError((sid, scale, grid_shape, h, w))
    return {
        "scroll": obj,
        "segment": folder,
        "mesh": base,
        "teacher": url,
        "native_hw": [h, w],
        "fine_hw": fine,
        "mesh_sha256": {p.name: digest(p) for p in sorted(out.glob("*.tif"))},
    }


def extract_masks(rows):
    """Stream the archive once. Only its middle plane can carry labels."""
    pending = {
        sid for sid in rows if sid != EXCLUDE and not (SRC / sid / "mask.png").is_file()
    }
    if not pending:
        return
    masks = {}
    with tarfile.open(SRC / "labels.tar", mode="r|", bufsize=1 << 20) as tar:
        for item in tar:
            path = item.name.split("/")
            if len(path) != 6 or not item.isfile() or path[4] != "0":
                continue
            sid = path[2][:14]
            if sid not in pending:
                continue
            row = rows[sid]
            if path[-1] == ".zarray":
                meta = json.load(tar.extractfile(item))
                d, h, w = meta["shape"]
                if meta["chunks"] != [d, 128, 128] or meta["dtype"] != "|u1":
                    raise ValueError(meta)
                codec = numcodecs.get_codec(meta["compressor"])
                if sid not in masks:
                    masks[sid] = np.zeros((h, w), dtype="u1")
            elif not path[-1].startswith("."):
                _, y, x = [int(i) * 128 for i in path[-1].split(".")]
                sub = masks[sid][y : y + 128, x : x + 128]
                plane = np.frombuffer(
                    codec.decode(tar.extractfile(item).read()), "u1"
                ).reshape(d, 128, 128)[int(row["label_z"])]
                bit = 2 if path[3].endswith("_inklabels.zarr") else 1
                sub |= (plane[: sub.shape[0], : sub.shape[1]] > 0).astype("u1") * bit
            if len(masks) > 1:
                old = next(iter(masks))
                save_mask(old, rows[old], masks.pop(old))
                pending.remove(old)
    for sid, mask in masks.items():
        save_mask(sid, rows[sid], mask)
        pending.remove(sid)
    if pending:
        raise ValueError(f"no labels for {pending}")


def save_mask(sid, row, mask):
    counts = np.bincount(mask.ravel(), minlength=4)
    if counts[1] + counts[3] != int(row["supervised_px"]) or not counts[3]:
        raise ValueError((sid, counts, row["supervised_px"]))
    path = SRC / sid
    path.mkdir(exist_ok=True)
    Image.fromarray(mask).save(path / "mask.tmp.png", compress_level=1)
    (path / "mask.tmp.png").replace(path / "mask.png")


def main():
    fetch(
        READER + "manifest.csv",
        SRC / "manifest.csv",
        "18e1604ea5aacc1fe1b4694176375e919b06540763a19e701fc5c31dffaaf9f3",
    )
    fetch(
        READER + "reader-v2-dense-native-labels.tar",
        SRC / "labels.tar",
        "fb9140a37d2ceb5fb184894e33a4d9e0657f52ce47927fc6d76e89ddfc11b2a5",
    )
    rows = catalog()
    with ThreadPoolExecutor(8) as pool:
        jobs = {sid: pool.submit(acquire, r) for sid, r in rows.items()}
        extract_masks(rows)
        summary = {sid: job.result() for sid, job in jobs.items()}
    (SRC / "geometry.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"{len(summary)} meshes including excluded 9B; masks verified against published pixel counts"
    )


if __name__ == "__main__":
    main()
