"""Gather evaluation-only 17-layer crops. No training files or predictions consulted."""

import json
from pathlib import Path

import numpy as np
import zarr

from pack import write_json
from rescue_data import HOME, ct_chips
from rescue_sources import projection
from score import DATA, OUT
from sources import S3, digest, session
from v3_data import C

CT_PROTOCOL = Path(__file__).with_name("rescue_ct_protocol.json")
PLAN = json.loads(CT_PROTOCOL.read_text())
TEST = HOME / "test"


def eligible(label):
    h, w = np.array(label.shape) // C
    inside = label[: h * C, : w * C].reshape(h, C, w, C)
    y, x = np.nonzero(np.count_nonzero(inside, axis=(1, 3)) >= PLAN["support"])
    return np.column_stack((y, x)) * C, inside[y, :, x, :]


def nine_b():
    record = next(
        r
        for r in json.loads((OUT / "selection.json").read_text())
        if r["object"] == "0009B"
    )
    seg = record["segment"]
    folder = DATA / "consensus" / seg
    arrays = [
        zarr.open_array(folder / f"{k}.zarr/0", mode="r")
        for k in ("validation", "supervision", "inklabels")
    ]
    axes = tuple(
        np.clip(projection(n, f, 0), 0, f - 1)
        for n, f in zip(record["native_shape"], arrays[0].shape, strict=True)
    )
    valid = (arrays[0].oindex[axes] > 0) & (arrays[1].oindex[axes] > 0)
    label = valid.astype("u1") + (valid & (arrays[2].oindex[axes] > 0))
    if (
        valid.sum() != record["reference_n"]
        or (label == 2).sum() != record["reference_ink"]
    ):
        raise ValueError("wrong 9B validation mask")
    source = f"{S3}PHerc0009B/segments/{seg}/surface-volumes/8.64um-1.2m-116keV-volume-20250521125136.zarr"
    return {
        "sid": seg[:14],
        "segment": seg,
        "source": source,
        "scroll": "0009B",
        "labels": record["reference"],
        "origin": [0, 0],
    }, label


def views():
    yield nine_b()
    root = DATA / "v3/test"
    pins = {
        k: v
        for v, k in (s.split() for s in (root / "SHA256SUMS").read_text().splitlines())
    }
    for c in json.loads((root / "cases.json").read_text()):
        if c["scroll"] != "0841":
            continue
        path = root / (c["sid"] + "-labels.npy")
        if digest(path) != pins[path.name]:
            raise ValueError("changed PHerc0841 reference")
        yield (
            {
                k: c[k]
                for k in ("sid", "segment", "source", "scroll", "labels", "origin")
            },
            np.load(path, mmap_mode="r"),
        )


def main():
    TEST.mkdir(parents=True, exist_ok=True)
    cases = []
    for spec, label in views():
        pos, rows = eligible(label)
        pos += spec["origin"]
        res = session().get(spec["source"] + "/0/.zarray", timeout=25)
        res.raise_for_status()
        shape = res.json()["shape"]
        if (pos % C).any() or not (pos + C <= shape[1:]).all():
            raise ValueError("off-grid reference tile")
        dest = TEST / (spec["sid"] + ".npz")
        if dest.exists():
            with np.load(dest) as f:
                np.testing.assert_array_equal(f["label"], rows)
                np.testing.assert_array_equal(f["origin_yx"], pos)
        else:
            stack = ct_chips(spec["source"], shape, pos)
            tmp = dest.with_suffix(".part.npz")
            np.savez_compressed(tmp, ct=stack, label=rows, origin_yx=pos)
            tmp.replace(dest)
        spec.update(
            n=len(rows),
            support=int(np.count_nonzero(rows)),
            ink=int((rows == 2).sum()),
            sha256=digest(dest),
        )
        print(spec["sid"], len(rows), spec["support"], spec["ink"], flush=True)
        cases.append(spec)
    write_json(TEST / "sources.json", cases)


if __name__ == "__main__":
    main()
