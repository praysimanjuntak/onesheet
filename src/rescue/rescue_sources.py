"""Align team ink maps tile by tile. Store only native canvases, never full fine scans."""

import argparse
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image
from requests.exceptions import ChunkedEncodingError, ConnectionError, Timeout

from pack import write_json
from references import SEGMENTS
from sources import ROOT, S3, SRC, digest, fetch_mesh, mesh_url, session

HOME = ROOT / "rescue"
CACHE = HOME / "sources"
PROTOCOL = Path(__file__).with_name("rescue_protocol.json")
PLAN = json.loads(PROTOCOL.read_text())


def projection(n, f, level, registered=True):
    """Native pixel centers to nearest fine sample; outside indices stay outside."""
    shift = 10 / 2**level if registered else 0
    return np.rint(
        (np.arange(n) + (10.5 if registered else 0.5)) * f / n - 0.5 - shift
    ).astype(int)


def aligned(path, shape, level, plain):
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        if page.dtype != np.uint8 or len(page.shape) != 2 or not page.is_tiled:
            raise ValueError(f"expected a tiled uint8 ink map: {path}")
        native = level is None
        if native and tuple(shape) != page.shape:
            raise ValueError("wrong native prediction canvas")
        if native:
            return [page.asarray(maxworkers=2)], page.shape
        axes = [
            [
                projection(n, f, level, mode)
                for n, f in zip(shape, page.shape, strict=True)
            ]
            for mode in ([True, False] if plain else [True])
        ]
        outputs = [np.zeros(shape, "u1") for _ in axes]
        for piece, (_, _, y, x, _), _ in page.segments(
            maxworkers=2, buffersize=4194304
        ):
            if piece is None:
                continue
            a = piece[0, :, :, 0]
            for out, (r, c) in zip(outputs, axes, strict=True):
                i, k = r.searchsorted([y, min(y + len(a), page.shape[0])])
                j, m = c.searchsorted([x, min(x + a.shape[1], page.shape[1])])
                out[i:k, j:m] = a[np.ix_(r[i:k] - y, c[j:m] - x)]
        return outputs, page.shape


def download(url, dest):
    # A dropped stream should cost one byte range, not the whole fine TIFF.
    with session().head(url, timeout=30) as response:
        response.raise_for_status()
        size = int(response.headers["Content-Length"])
        etag = response.headers["ETag"]
    step = 8 << 20
    with dest.open("wb") as stream:
        for start in range(0, size, step):
            end = min(start + step, size) - 1
            headers = {"If-Match": etag, "Range": f"bytes={start}-{end}"}
            for attempt in range(3):
                try:
                    part = session().get(url, headers=headers, timeout=(10, 40))
                    part.raise_for_status()
                    break
                except (ChunkedEncodingError, ConnectionError, Timeout):
                    if attempt == 2:
                        raise
            if (
                part.status_code != 206
                or part.headers["Content-Range"] != f"bytes {start}-{end}/{size}"
                or len(part.content) != end - start + 1
                or part.headers["ETag"] != etag
            ):
                raise ValueError(f"invalid TIFF range: {url}")
            stream.write(part.content)


def sources(obj, segment, shape, kinds, plain=False):
    sid = segment[:14]
    folder = CACHE / sid
    folder.mkdir(parents=True, exist_ok=True)
    base = f"{S3}PHerc{obj}/segments/{segment}/ink-detection/PHerc{obj}-{sid}-"
    for kind in kinds:
        suffix = PLAN["maps"][kind]
        if obj == "0139":
            suffix = suffix.replace("20260521123630", "20260413113053").replace(
                "20260309142202", "20260102150214"
            )
        elif obj == "0009B":
            suffix = suffix.replace(
                "9.362um-1.2m-113keV-volume-20250804134230",
                "8.64um-1.2m-116keV-volume-20250521125136",
            ).replace(
                "2.399um-0.22m-78keV-volume-20260309142202",
                "2.401um-0.35m-77keV-volume-20250820154339",
            )
        elif obj == "0841":
            suffix = suffix.replace(
                "9.362um-1.2m-113keV-volume-20250804134230",
                "9.366um-1.2m-113keV-volume-20250821151531",
            ).replace(
                "2.399um-0.22m-78keV-volume-20260309142202",
                "2.403um-0.22m-77keV-volume-20260319124803",
            )
        url = base + suffix
        names = [kind] + ([kind + "-resize"] if plain else [])
        meta = folder / f"{kind}.json"
        if meta.exists():
            info = json.loads(meta.read_text())
            if (
                info["url"] != url
                or info["shape"] != list(shape)
                or list(info["outputs"]) != names
            ):
                raise ValueError(f"stale inputs: {meta}")
            for name, sha in info["outputs"].items():
                if digest(folder / f"{name}.png") != sha:
                    raise ValueError(f"cached map changed: {name}")
            continue
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            path = Path(tmp) / "source.tif"
            download(url, path)
            sha = digest(path)
            maps, hw = aligned(path, shape, {"micro": 1, "fine": 0}.get(kind), plain)
        output = {}
        for name, image in zip(names, maps, strict=True):
            p = folder / f"{name}.png"
            Image.fromarray(image).save(p, compress_level=1)
            output[name] = digest(p)
        write_json(
            meta,
            {
                "url": url,
                "sha256": sha,
                "source_hw": hw,
                "shape": shape,
                "outputs": output,
            },
        )
        print(sid, kind, hw, sha, flush=True)
        del maps, image


def prepare(seg):
    folder = CACHE / seg[:14]
    if seg in SEGMENTS[:-1]:
        ref = SRC / "references" / seg
        meta = json.loads((ref / "supervision.zarr/0/zarr.json").read_text())
        sources("0139", seg, meta["shape"], ["micro", "fine"], plain=True)
    else:
        fetch_mesh(mesh_url(PLAN["object"], seg), folder)
        with tifffile.TiffFile(folder / "x.tif") as f:
            shape = [20 * n for n in f.pages[0].shape]
        sources(PLAN["object"], seg, shape, PLAN["maps"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("subset", choices=["train", "reference"])
    args = cli.parse_args()
    with ThreadPoolExecutor(2) as pool:
        list(
            pool.map(
                prepare, PLAN["segments"] if args.subset == "train" else SEGMENTS[:-1]
            )
        )
