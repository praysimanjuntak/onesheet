"""Build OneSheet Rescue from public PHerc0814 scans. Never open transfer labels."""

import csv
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
from requests.exceptions import ChunkedEncodingError, ConnectionError, Timeout

from canvases import permitted
from core_data import read_png
from pack import write_json
from rescue_sources import CACHE, HOME, PLAN, PROTOCOL
from score import OUT, write_csv
from sources import S3, SRC, digest, mesh, mesh_url, volume
from v3_data import C, slab, surface

TRAIN = HOME / "train"
SCORES = ("reader", "argus", "v4")


def fine_labels(fine):
    single = np.zeros_like(fine)
    single[(fine > 0) & (fine <= 64)] = 1
    single[fine >= 128] = 2
    return single


def classify(fine, micro):
    """0 unknown, 1 blank, 2 ink. Zero-valued map pixels never vote for blank."""
    single = fine_labels(fine)
    dual = single.copy()
    dual[(single == 1) & ((micro == 0) | (micro > 40))] = 0
    dual[(single == 2) & (micro < 130)] = 0
    return single, dual


def disagreements(labels, scores):
    """Count native-reader conflicts with the fine-scan consensus, -1 if unavailable."""
    flips = ((scores >= 128) != (labels == 2)).sum(axis=0, dtype="i1")
    flips[(labels == 0) | ~(scores > 0).all(axis=0)] = -1
    return flips


def legal_tiles(grid):
    # Reserve +/-8 samples, interpolation support and the half-open upper endpoint.
    ok = permitted(grid, PLAN["z_stop"] - 10, set())
    h, w = np.multiply(ok.shape, 20)
    for y in range(0, h - C + 1, C):
        for x in range(0, w - C + 1, C):
            if ok[
                y // 20 : (y + C - 1) // 20 + 1, x // 20 : (x + C - 1) // 20 + 1
            ].all():
                yield y, x


def crop(image, corners):
    return np.stack([image[y : y + C, x : x + C] for y, x in corners])


def channel(root, name, meta):
    path = root / (name + ".png")
    if digest(path) != meta["outputs"][name]:
        raise ValueError(f"unverified score map: {path}")
    return read_png(path)


def select(seg, rng):
    obj, sid = PLAN["object"], seg[:14]
    root = CACHE / sid
    grid = mesh(root)
    metadata = json.loads((root / "meta.json").read_text())
    if not np.allclose(metadata["scale"], 0.05):
        raise ValueError("expected a native grid-20 mesh")
    zarr_url = f"{S3}PHerc{obj}/segments/{seg}/surface-volumes/" + PLAN["surface"]
    h, w = np.multiply(grid.shape[:2], 20).tolist()
    maps = {k: json.loads((root / f"{k}.json").read_text()) for k in PLAN["maps"]}
    if any(
        m["shape"] != [h, w] or f"/segments/{seg}/" not in m["url"]
        for m in maps.values()
    ):
        raise ValueError(f"incompatible image frame: {sid}")
    locations = list(legal_tiles(grid))
    fine, micro = [
        crop(channel(root, name, maps[name]), locations) for name in ("fine", "micro")
    ]
    _, labels = classify(fine, micro)
    pos = (labels == 2).sum((1, 2))
    neg = (labels == 1).sum((1, 2))
    ids = np.flatnonzero((pos >= 128) & (neg >= 512))
    if not len(ids):
        raise ValueError(f"no eligible dual-scan tiles on {sid}")
    good = [locations[i] for i in ids]
    scores = np.stack([crop(channel(root, k, maps[k]), good) for k in SCORES], axis=1)
    conflict = np.stack(
        [disagreements(labels[idx], p) for idx, p in zip(ids, scores, strict=True)]
    )
    totals = (conflict >= 0).sum((1, 2))
    if not totals.all():
        raise ValueError("missing native reads on a training tile")
    fraction = (conflict >= 2).sum((1, 2)) / totals
    n = min(len(ids), PLAN["chips_per_mesh"])
    order = np.argsort(-fraction, kind="stable")
    cut = n // 2
    chosen = np.r_[order[:cut], rng.choice(order[cut:], n - cut, replace=False)]
    ids_all = np.r_[chosen, np.setdiff1d(np.arange(len(ids)), chosen)]
    rows = []
    for j, k in enumerate(ids_all):
        y, x = good[k]
        bounds = grid[
            y // 20 : (y + C - 1) // 20 + 2, x // 20 : (x + C - 1) // 20 + 2
        ].reshape(-1, 3)[:, ::-1]
        # Enclose all source quads, native CT depth and trilinear support (half-open ZYX).
        lo = np.floor(bounds.min(0)).astype(int) - 9
        hi = np.ceil(bounds.max(0)).astype(int) + 10
        if (lo < 0).any() or hi[0] > PLAN["z_stop"]:
            raise ValueError("CT crop out of bounds")
        rows.append(
            {
                "sid": sid,
                "row": y,
                "col": x,
                "sample": "extra"
                if j >= n
                else ("disagreement" if j < cut else "uniform_rest"),
                **{
                    f"{axis}{end}": int(v)
                    for end, corner in enumerate((lo, hi))
                    for axis, v in zip("zyx", corner, strict=True)
                },
            }
        )
    data = {
        "fine": fine[ids[ids_all]],
        "micro": micro[ids[ids_all]],
        "target": labels[ids[ids_all]],
        "scores": scores[ids_all],
        "conflicts": conflict[ids_all],
    }
    manifest = {
        "scroll": obj,
        "segment": seg,
        "surface": zarr_url,
        "mesh": mesh_url(obj, seg),
        "mesh_sha256": {
            f: digest(root / f) for f in ("meta.json", "x.tif", "y.tif", "z.tif")
        },
        "maps": maps,
        "complete_tiles": len(locations),
        "eligible_tiles": len(good),
        "selected": n,
        "before_ct_veto": int(np.count_nonzero(labels[ids])),
    }
    return manifest, rows, data


def fetch_chip(job):
    for i in range(3):
        try:
            slab(job)
            return
        except (ChunkedEncodingError, ConnectionError, Timeout):
            if i == 2:
                raise


def ct_chips(url, shape, origins):
    base = surface(url, shape)
    stack = np.empty((len(origins), 17, C, C), "u1")
    with ThreadPoolExecutor(6) as pool:
        jobs = [
            (base, int(y) // C, int(x) // C, shape[0] // 2 - 8, a)
            for (y, x), a in zip(origins, stack, strict=True)
        ]
        list(pool.map(fetch_chip, jobs))
    if not stack.any((1, 2, 3)).all():
        raise ValueError("missing public CT block")
    return stack


def exclude_missing(ct, labels, conflicts):
    missing = ~ct.any(axis=1)
    labels[missing] = 0
    conflicts[missing] = -1


def save_chips(sid, meta, rows, data):
    shape = (28, *meta["maps"]["reader"]["shape"])
    canvas = np.zeros(shape[1:], "u1")
    n = meta["selected"]
    for suffix, subset in [("", slice(0, n)), ("-extra", slice(n, None))]:
        part = rows[subset]
        if not part:
            continue
        path = TRAIN / f"{sid}{suffix}.npz"
        batch = {k: v[subset] for k, v in data.items()}
        origins = np.array([[r["row"], r["col"]] for r in part], "i4")
        if path.exists():
            with np.load(path) as previous:
                np.testing.assert_array_equal(previous["origin_yx"], origins)
                ct = previous["ct"]
        else:
            ct = ct_chips(meta["surface"], shape, origins)
        exclude_missing(ct, batch["target"], batch["conflicts"])
        for row, (y, x), label, conflict in zip(
            part, origins, batch["target"], batch["conflicts"], strict=True
        ):
            canvas[y : y + C, x : x + C] = label
            row.update(
                ink=int((label == 2).sum()),
                blank=int((label == 1).sum()),
                two_or_more=int((conflict >= 2).sum()),
                all_three=int((conflict == 3).sum()),
            )
        tmp = path.with_suffix(".part.npz")
        np.savez_compressed(tmp, **batch, origin_yx=origins, ct=ct)
        tmp.replace(path)
        meta["extra_sha256" if suffix else "chips_sha256"] = digest(path)
        del ct
    mask = TRAIN / f"{sid}.png"
    Image.fromarray(canvas).save(mask, compress_level=2)
    meta.update(
        mask_sha256=digest(mask),
        ink=sum(r["ink"] for r in rows),
        blank=sum(r["blank"] for r in rows),
    )


def main():
    TRAIN.mkdir(exist_ok=True, parents=True)
    with (SRC / "manifest.csv").open() as f:
        original = {r["segment"][:14] for r in csv.DictReader(f)}
    records, metadata = [], {}
    rng = np.random.default_rng(PLAN["seed"])
    for seg in PLAN["segments"]:
        sid = seg[:14]
        if sid in original or sid in metadata:
            raise ValueError(f"duplicate or Reader v2 training segment: {sid}")
        meta, rows, data = select(seg, rng)
        print(
            sid,
            meta["complete_tiles"],
            meta["eligible_tiles"],
            "eligible, selected",
            meta["selected"],
            flush=True,
        )
        save_chips(sid, meta, rows, data)
        metadata[sid] = meta
        records.extend(rows)
        print(
            sid,
            meta["ink"],
            "ink",
            meta["blank"],
            "blank",
            meta["chips_sha256"],
            flush=True,
        )
    write_csv("rescue-chips.csv", records)
    canvases = [
        {
            "scroll": "PHerc" + PLAN["object"],
            "sid": sid,
            "name": meta["segment"],
            "source": meta["surface"],
            "canvas": "x".join(map(str, [28, *meta["maps"]["reader"]["shape"]])),
            "plane": 14,
            "z_stop": PLAN["z_stop"],
            "ink": meta["ink"],
            "no_ink": meta["blank"],
            "sha256": meta["mask_sha256"],
        }
        for sid, meta in metadata.items()
    ]
    with (TRAIN / "canvases.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(canvases[0]))
        writer.writeheader()
        writer.writerows(canvases)
    write_json(
        OUT / "rescue-manifest.json",
        {
            "protocol_sha256": digest(PROTOCOL),
            "source_manifest_sha256": digest(SRC / "manifest.csv"),
            "volume": volume(PLAN["object"]),
            "chips": len(records),
            "segments": metadata,
        },
    )


if __name__ == "__main__":
    main()
