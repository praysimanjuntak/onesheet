"""Extract native CT along unmodified Duet query normals; no class inputs."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ct_boxes import assemble, coords
from depth_rays import HOME
from duet import PACK, SCROLLS
from pairs import profile
from sources import digest, verified_block, volume

DEST = HOME / "external"
QUERIES = {
    "0841": (
        "1cf2b52249afb5693a9474271cd7a4af78204c4eecbfd3d46ebd991818bc5e3c",
        "61d4736ed10ad7a42ddd1e57b6d43fb2b11362ec4f0f45125646da8f21e9a382",
    ),
    "1447": (
        "3305c9ece4f2cff682dd01818b1b52335a7ea8e09990581556919235f2698c97",
        "ed011aa0d737b828043b47c89ff6a032afda808da6a1a33b3d86eebb295484b6",
    ),
}
GRID = np.arange(-18, 19, dtype="f4") * 0.5


def boxes(zyx):
    # Partition by the same review cells used for native v0.4 verification.
    _, ix, counts = np.unique(
        zyx.mean(1).astype(int) // 128, axis=0, return_inverse=True, return_counts=True
    )
    for ids in np.split(np.argsort(ix), counts.cumsum()[:-1]):
        p = zyx[ids]
        lo = np.floor(p.min((0, 1))).astype(int) - 10
        hi = np.ceil(p.max((0, 1))).astype(int) + 11
        yield ids, (lo, hi)


def native_rays(obj):
    qpath = PACK / (obj + "-queries.npz")
    cpath = PACK / (obj + "-ct.json")
    if (digest(qpath), digest(cpath)) != QUERIES[obj]:
        raise ValueError("expected v0.4 queries and CT manifest")
    with np.load(qpath) as q:
        xyz, norm = q["zyx"], q["normal_zyx"]
    meta = json.loads(cpath.read_text())
    assert meta["base"] == volume(obj) + "/0/"
    groups = list(boxes(xyz))
    keys = sorted(
        {tuple(int(v) for v in key) for _, box in groups for key in coords(box)}
    )
    if obj == "1447" and max((k[0] + 1) * 128 for k in keys) > 16198:
        raise ValueError("reserved CT chunk")
    # Resolve every address against the published allow-list before requesting data.
    jobs = []
    for key in keys:
        slug = "/".join(map(str, key))
        jobs.append(
            {
                "scroll": obj,
                "site": slug,
                "index": key,
                "ct_sha256": meta["chunks"][slug],
            }
        )
    print(obj, len(keys), "verified addresses", flush=True)
    with ThreadPoolExecutor(10) as pool:
        blocks = dict(zip(keys, pool.map(verified_block, jobs), strict=True))
    rays = np.empty((*xyz.shape[:2], len(GRID)), "<u2")
    for ids, box in groups:
        ct = assemble(box, blocks.__getitem__)
        p = (xyz[ids].reshape(-1, 3) - box[0].astype("f4"))[:, ::-1]
        n = norm[ids].reshape(-1, 3)[:, ::-1]
        values = profile(ct, p, n, GRID)
        rays[ids] = np.rint(values.reshape(len(ids), 2, -1) * 256).astype("<u2")
    return rays


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    for obj in SCROLLS:
        rays = native_rays(obj)
        np.savez_compressed(DEST / (obj + ".npz"), rays=rays)
        print(obj, "saved", rays.shape, flush=True)


if __name__ == "__main__":
    main()
