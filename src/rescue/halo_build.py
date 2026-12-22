"""Build Halo from the Rescue kit and public native PHerc0814 surfaces, not reference labels."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from halo import HOME, MANIFEST, PLAN, PROTOCOL, layout, load, pinned, window
from rescue_data import CACHE, ct_chips, legal_tiles
from rescue_sources import PLAN as RESCUE
from rescue_v3 import PLAN as V3
from rescue_v3 import shards, validate_pair
from sources import digest, fetch, mesh


def footprint(grid, y, x):
    # Include every supporting quad vertex, eight CT layers and interpolation.
    xyz = grid[y // 20 : (y + 127) // 20 + 2, x // 20 : (x + 127) // 20 + 2].reshape(
        -1, 3
    )[:, ::-1]
    lo = np.floor(xyz.min(0)).astype("i4") - 9
    hi = np.ceil(xyz.max(0)).astype("i4") + 10
    if (lo < 0).any() or hi[0] > RESCUE["z_stop"]:
        raise ValueError("context extends outside training bounds")
    return [lo, hi]


def neighborhoods(available, legal):
    result = {}
    for y, x in sorted(available):
        tiles = [(y + i, x + j) for i in (-128, 0, 128) for j in (-128, 0, 128)]
        if all(t in legal for t in tiles):
            result[y, x] = tiles
    return result


def build(sid, spec, known):
    root = CACHE / sid
    for key, sha in spec["mesh_sha256"].items():
        fetch(spec["mesh"] + key, root / key, sha)
    grid = mesh(root)
    groups = neighborhoods(known, set(legal_tiles(grid)))
    origins = sorted({p for group in groups.values() for p in group})
    if len(groups) != PLAN["centers"][sid] or len(origins) != PLAN["tiles"][sid]:
        raise ValueError("training coverage changed: " + sid)
    bounds = np.array([footprint(grid, y, x) for y, x in origins])
    index = {p: i for i, p in enumerate(origins)}
    ids = np.array([[index[p] for p in row] for row in groups.values()], "i4").reshape(
        -1, 3, 3
    )
    positions = np.array(origins, "i4")
    centers = np.array(list(groups), "i4")
    layout(centers, positions, ids)
    missing = [p for p in origins if p not in known]
    fresh = ct_chips(spec["surface"], (28, *spec["maps"]["reader"]["shape"]), missing)
    new = dict(zip(missing, fresh, strict=True))
    ct = np.stack([known[p][0] if p in known else new[p] for p in origins])
    targets = np.stack([known[p][1] for p in groups])
    validate_pair(ct[ids[:, 1, 1]], targets)
    a, b = targets.transpose(1, 0, 2, 3)
    path = HOME / (sid + ".npz")
    np.savez_compressed(
        path,
        ct=ct,
        tile_yx=positions,
        tiles=ids,
        origin_yx=centers,
        bounds_zyx=bounds,
        uncertain=a,
        opposing_fine=b,
    )
    return {
        "sha256": digest(path),
        "centers": len(centers),
        "tiles": len(ct),
        "new_tiles": len(missing),
        "ink": int((a == 2).sum()),
        "blank": int((a == 1).sum()),
        "empty_ink_centers": int((a != 2).all((1, 2)).sum()),
        "exchanged": int(((a == 0) & (b != 0)).sum()),
        "bounds_zyx": [bounds[:, 0].min(0).tolist(), bounds[:, 1].max(0).tolist()],
        "surface": spec["surface"],
        "mesh": spec["mesh"],
        "mesh_sha256": spec["mesh_sha256"],
    }


def main():
    HOME.mkdir(parents=True, exist_ok=True)
    for name, sha in PLAN["pins"].items():
        if (
            name
            in (
                "rescue_protocol.json",
                "rescue_v3_protocol.json",
                "results/rescue-manifest.json",
            )
            and digest(pinned(name)) != sha
        ):
            raise ValueError("changed source: " + name)
    original = json.loads(Path("results/rescue-manifest.json").read_text())["segments"]
    if V3["arms"] != PLAN["masks"] or original.keys() != PLAN["centers"].keys():
        raise ValueError("unexpected training sources")
    chips = defaultdict(dict)
    for sid, loc, ct, masks in shards():
        for pos, c, m in zip(loc, ct, masks, strict=True):
            key = tuple(map(int, pos))
            if key in chips[sid]:
                raise ValueError("duplicate source tile")
            chips[sid][key] = c, m
    segments = {}
    for sid in PLAN["centers"]:
        segments[sid] = build(sid, original[sid], chips[sid])
        print(
            sid, segments[sid]["sha256"], segments[sid]["new_tiles"], "new", flush=True
        )
    manifest = {
        "protocol_sha256": digest(PROTOCOL),
        "scroll": "0814",
        "layers": [6, 22],
        "segments": segments,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    for sid in segments:
        d = load(sid)
        for i, pos in enumerate(d["origin_yx"]):
            c, m = chips[sid][tuple(pos)]
            np.testing.assert_array_equal(window(d, i)[:, 128:256, 128:256], c)
            for j, k in enumerate(PLAN["masks"]):
                np.testing.assert_array_equal(d[k][i], m[j])
    print("Every center and both masks match v0.8")


if __name__ == "__main__":
    main()
