"""Build or replay the full component dataset. The public bundle contains no source coordinates."""

import argparse
import hashlib
import json

import numpy as np

from cuts import HOME, INDEX, PACK, PATCHES, read_scores
from piece_io import BASE, patch
from piece_score import PROTOCOL
from pieces import footprint, quad_mask
from slip_field import field
from sources import digest, fetch
from split_mesh import INDEX as MANIFEST
from split_mesh import LABELS, RULE, edge_maps, predict

OTHER = HOME / "other"
COHORTS = HOME / "cohorts.json"
SCORES = HOME / "external.npz"


def other_sources():
    pins = json.loads(PROTOCOL.read_text())
    if digest(COHORTS) != pins["selection_sha256"]:
        raise ValueError("unexpected input selection")
    return json.loads(COHORTS.read_text())


def collect():
    grids = {}
    for cohort, keys in other_sources().items():
        for key in keys:
            files = ["x.tif", "y.tif", "z.tif"]
            if cohort != "legacy":
                files.append("mask.tif")
            for f in files:
                fetch(BASE + key + "/" + f, OTHER / key / f)
            grids[key] = patch(
                OTHER / key, key, {f: digest(OTHER / key / f) for f in files}
            )
    samples = field(grids)
    if (
        hashlib.sha256(samples).hexdigest()
        != "db37b031443c112ce55a7ea10ff1c01a871049d104b0ba15c68ba0b256d0107c"
    ):
        raise ValueError("Lasagna samples differ from the measured field")
    print("Sampled normals:", int(samples.any(1).sum()), "/", len(samples))
    arrays = {}
    offset = 0
    for key, xyz in grids.items():
        stop = offset + int(np.isfinite(xyz).all(-1).sum())
        valid, maps = edge_maps(xyz, samples[offset:stop])
        offset = stop
        arrays[key + "_valid"] = valid
        arrays[key + "_r"], arrays[key + "_c"] = maps
    if offset != len(samples):
        raise ValueError("unused field samples")
    np.savez_compressed(SCORES, **arrays)


def build():
    source = json.loads(INDEX.read_text())
    external = other_sources()
    if digest(PACK) != source["sha256"]:
        raise ValueError("unexpected v0.11 scores")
    data = {}
    index = {}
    for group, keys in {"switch": source["patches"], **external}.items():
        seen = 0
        with np.load(PACK if group == "switch" else SCORES) as scores:
            for key in keys:
                if group == "switch":
                    folder = PATCHES / key
                    files = source["patches"][key]
                else:
                    folder = OTHER / key
                    files = {
                        f: digest(folder / f)
                        for f in ("x.tif", "y.tif", "z.tif", "mask.tif")
                        if f != "mask.tif" or group != "legacy"
                    }
                xyz = patch(folder, key, files)
                labels = predict(xyz, *read_scores(scores, key))
                data[key] = labels
                n = int(labels.max())
                seen += n
                base = quad_mask(footprint(xyz))
                kept = quad_mask(labels)
                if (kept & ~base).any():
                    raise ValueError("proposed geometry crossed the original footprint")
                data[key + "_removed"] = base & ~kept
                index[key] = {
                    "cohort": group,
                    "files": files,
                    "pieces": n,
                    "quads": int(kept.sum()),
                    "raw_quads": int(base.sum()),
                }
        print(group, len(keys), seen)
    np.savez_compressed(LABELS, **data)
    info = {
        "rule": RULE,
        "sha256": digest(LABELS),
        "external_scores_sha256": digest(SCORES),
        "patches": index,
    }
    MANIFEST.write_text(json.dumps(info, indent=1) + "\n")
    print("Pack", len(index), "patches", LABELS.stat().st_size, "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("scores", "build"))
    if parser.parse_args().action == "scores":
        collect()
    else:
        build()
