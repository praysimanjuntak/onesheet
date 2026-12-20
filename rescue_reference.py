"""Compare registration and dual-scan filtering to matched controls on PHerc0139."""

import argparse
import json

import numpy as np
import zarr
from PIL import Image

from duet_panels import densest, sheet, target
from pack import write_json
from references import SEGMENTS
from rescue_data import CACHE, HOME, channel, classify
from score import OUT, write_csv
from sources import SRC, digest

REF = HOME / "reference"


def prepare():
    REF.mkdir(exist_ok=True, parents=True)
    provenance = []
    for r in json.loads((OUT / "references.json").read_text()):
        seg = r["segment"]
        if seg not in SEGMENTS[:-1]:
            continue
        root = SRC / "references" / seg
        maps = CACHE / seg[:14]
        annotations = {}
        for key in ("supervision", "inklabels"):
            path = root / f"{key}.zarr/0"
            annotations[key] = zarr.open_array(path, mode="r")[:] > 0
        support = annotations["supervision"]
        y, x = np.nonzero(support)
        truth = annotations["inklabels"][y, x]
        if len(y) != r["supervised"] or truth.sum() != r["ink"]:
            raise ValueError("inconsistent public reference support")
        info = {
            k: json.loads((maps / f"{k}.json").read_text()) for k in ("micro", "fine")
        }
        if info["fine"]["sha256"] != r["sha256"]:
            raise ValueError("2.399um teacher has changed")
        fields = {}
        for spec in info.values():
            for k in spec["outputs"]:
                a = channel(maps, k, spec)
                if a.shape != support.shape:
                    raise ValueError("registered scores and references differ in shape")
                fields[k] = a[y, x]
        dest = REF / f"{seg[:14]}.npz"
        np.savez_compressed(
            dest,
            shape=support.shape,
            yx=np.column_stack((y, x)).astype("u2"),
            ink=truth,
            **fields,
        )
        provenance.append(
            {
                "segment": seg,
                "maps": info,
                "labels": r["labels"],
                "source_sha256": {
                    str(p.relative_to(root)): digest(p)
                    for k in annotations
                    for p in sorted((root / (k + ".zarr/0")).rglob("*"))
                    if p.is_file()
                },
                "sha256": digest(dest),
            }
        )
    if tuple(r["segment"] for r in provenance) != SEGMENTS[:-1]:
        raise ValueError("incomplete PHerc0139 controls")
    write_json(REF / "sources.json", provenance)


def compare(yx, truth, fine, micro, old, current):
    """Match each retained quota within native 128px tile and proposed class."""
    raw, dual = classify(fine, micro)
    before = classify(old, current)[1]
    common = (before > 0) & (dual > 0)
    bad = (raw == 2) != truth
    expected = 0.0
    confident = np.zeros(len(truth), bool)
    cell = (
        yx[:, 0].astype("i4") // 128 * (int(yx[:, 1].max()) // 128 + 1)
        + yx[:, 1] // 128
    )
    for label in (1, 2):
        # A missing second scan is not evidence for either method.
        ids = np.flatnonzero((raw == label) & (micro != 0))
        if not len(ids):
            continue
        score = fine[ids] if label == 1 else 255 - fine[ids]
        ordered = ids[np.lexsort((score, cell[ids]))]
        sizes = np.bincount(cell[ids])
        quota = np.bincount(cell[dual == label], minlength=len(sizes))
        nwrong = np.bincount(cell[ids[bad[ids]]], minlength=len(sizes))
        expected += (quota * nwrong / np.maximum(sizes, 1)).sum()
        offset = np.cumsum(sizes) - sizes
        c = cell[ordered]
        confident[ordered[np.arange(len(ids)) - offset[c] < quota[c]]] = True
        np.testing.assert_array_equal(
            np.bincount(cell[confident & (raw == label)], minlength=len(sizes)), quota
        )
    result = {
        "n": len(truth),
        "ink": int(truth.sum()),
        "fine_labels": int((raw > 0).sum()),
        "micro_missing": int((micro == 0).sum()),
        "both_scored": int(((fine > 0) & (micro > 0)).sum()),
        "kept": int((dual > 0).sum()),
        "kept_ink": int((dual == 2).sum()),
        "fp": int(((dual == 2) & ~truth).sum()),
        "fn": int(((dual == 1) & truth).sum()),
        "errors": int(bad[dual > 0].sum()),
        "expected_uniform": float(expected),
        "confidence_errors": int(bad[confident].sum()),
        "common": int(common.sum()),
        "plain_wrong": int(((before[common] == 2) != truth[common]).sum()),
        "registered_wrong": int(bad[common].sum()),
    }
    return result, (np.where(confident, raw, 0), dual)


def main():
    rows, images = [], []
    for spec in json.loads((REF / "sources.json").read_text()):
        seg = spec["segment"]
        path = REF / f"{seg[:14]}.npz"
        if digest(path) != spec["sha256"]:
            raise ValueError("changed reference inputs")
        with np.load(path) as f:
            shape, yx, truth = tuple(f["shape"]), f["yx"], f["ink"]
            stats, (confident, dual) = compare(
                yx, truth, f["fine"], f["micro"], f["fine-resize"], f["micro-resize"]
            )
            fine = f["fine"]
        rows.append({"segment": seg, **stats})
        ref = np.zeros(shape, "u1")
        ref[tuple(yx.T)] = 1 + truth.astype("u1")
        y, x = densest(ref == 2)
        pos = yx.astype("i4") - [y, x]
        use = ((pos >= 0) & (pos < [256, 512])).all(1)

        def view(v, coords=tuple(pos[use].T), selected=use):
            image = np.zeros((256, 512), "u1")
            image[coords] = v[selected]
            return image

        images.append(
            (
                {"segment": "PHerc0139 / " + seg, "row": y, "col": x},
                [
                    target(ref[y : y + 256, x : x + 512]),
                    Image.fromarray(view(fine)),
                    target(view(confident)),
                    target(view(dual)),
                ],
            )
        )
    write_csv("rescue-reference.csv", rows)
    sheet(
        "rescue-reference",
        "OneSheet Rescue  /  Are the teaching labels reliable?",
        "Same quota in each tile and class across the whole view. White: ink. Black: blank. Navy: ignored. Highest annotated ink mass per view.",
        ["Reference", "2.399 um ink score", "Fine confidence", "Two scans agree"],
        images,
    )
    print({k: sum(r[k] for r in rows) for k in rows[0] if k != "segment"})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prepare", action="store_true")
    if cli.parse_args().prepare:
        prepare()
    main()
