"""Filter Reader V4 labels on complete tiles. No reference masks in the selector."""

import argparse
import csv
import json

import numpy as np
from PIL import Image

from core_data import read_png
from pack import write_json
from rescue_data import HOME, SCORES, TRAIN
from rescue_review import SOURCE, review
from rescue_test_data import TEST
from score import OUT, write_csv
from sources import digest

V4 = HOME / "v4"
ARMS = ("uncertain", "opposing_fine")


def filter_v4(scores, visible):
    """One 128px tile: V3, Argus, V4, fine. Return control and filtered labels."""
    if (
        scores.shape != (4, 128, 128)
        or scores.dtype != np.uint8
        or visible.shape != (128, 128)
        or visible.dtype != bool
    ):
        raise ValueError(
            "expected four uint8 maps and boolean CT visibility on one 128px tile"
        )
    result = np.zeros((2, 128, 128), "u1")
    for ink, candidates, _, ranked in review(scores, visible):
        for mask, omit in zip(result, ranked[:2], strict=True):
            mask.ravel()[candidates] = 1 + int(ink)
            mask.ravel()[omit] = 0
    return result


def paired(ct, maps):
    masks = np.stack(
        [
            filter_v4(scores, valid)
            for scores, valid in zip(maps, ct.any(1), strict=True)
        ],
        axis=1,
    )
    for code in (1, 2):
        n = (masks == code).sum((2, 3))
        np.testing.assert_array_equal(n[0], n[1])
    return masks


def train():
    source = json.loads((OUT / "rescue-manifest.json").read_text())
    with (TRAIN / "canvases.csv").open() as f:
        canvases = list(csv.DictReader(f))
    records = {a: [] for a in ARMS}
    summary = {}
    for row in canvases:
        sid = row["sid"]
        info = source["segments"][sid]
        if row["scroll"] != "PHerc0814":
            raise ValueError("unexpected training object")
        _, h, w = map(int, row["canvas"].split("x"))
        masks = np.zeros((2, h, w), "u1")
        n = swaps = 0
        for suffix, key in [("", "chips_sha256"), ("-extra", "extra_sha256")]:
            path = TRAIN / f"{sid}{suffix}.npz"
            if digest(path) != info[key]:
                raise ValueError("changed training chip")
            with np.load(path) as f:
                maps = np.concatenate((f["scores"], f["fine"][:, None]), axis=1)
                origins, ct = f["origin_yx"], f["ct"]
            pair = paired(ct, maps)
            n += int((ct.any(1) & (maps > 0).all(1)).sum())
            swaps += int(((pair[0] != 0) & (pair[1] == 0)).sum())
            for i, (r, c) in enumerate(origins):
                masks[:, r : r + 128, c : c + 128] = pair[:, i]
            V4.mkdir(exist_ok=True)
            np.savez_compressed(
                V4 / path.name, origin_yx=origins, **dict(zip(ARMS, pair, strict=True))
            )
            del ct, maps
        for arm, mask in zip(ARMS, masks, strict=True):
            dest = V4 / arm / f"{sid}.png"
            dest.parent.mkdir(exist_ok=True)
            Image.fromarray(mask).save(dest, compress_level=2)
            np.testing.assert_array_equal(read_png(dest), mask)
            blank, ink = map(int, np.bincount(mask.ravel(), minlength=3)[1:])
            records[arm].append(dict(row, sha256=digest(dest), ink=ink, no_ink=blank))
        summary[sid] = {
            "proposals": n,
            "kept_ink": ink,
            "kept_blank": blank,
            "ignored": n - ink - blank,
            "swaps": swaps,
        }
        del masks, mask
    for arm, data in records.items():
        with (V4 / arm / "canvases.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    write_json(OUT / "rescue-v4.json", summary)
    print(summary)


def evaluate():
    # Select on the entire CT tile, then intersect with the evaluation labels.
    pins = json.loads(SOURCE.read_text())
    rows = []
    for spec in json.loads((TEST / "sources.json").read_text()):
        sid = spec["sid"]
        path, score = TEST / (sid + ".npz"), TEST / (sid + "-review.npz")
        if digest(path) != spec["sha256"] or digest(score) != pins[sid]["sha256"]:
            raise ValueError("unexpected test CT or scores")
        with np.load(path) as f, np.load(score) as s:
            np.testing.assert_array_equal(f["origin_yx"], s["origin_yx"])
            masks = paired(f["ct"], np.stack([s[k] for k in (*SCORES, "fine")], axis=1))
            truth = f["label"]
        for arm, mask in zip(ARMS, masks, strict=True):
            use = (mask > 0) & (truth > 0)
            fp = int(((mask == 2) & (truth == 1)).sum())
            fn = int(((mask == 1) & (truth == 2)).sum())
            matched = int(use.sum())
            rows.append(
                {
                    "sid": sid,
                    "arm": arm,
                    "kept": int(np.count_nonzero(mask)),
                    "evaluated": matched,
                    "false_blank": fn,
                    "false_ink": fp,
                    "error": (fp + fn) / matched,
                    "coverage": matched / spec["support"],
                }
            )
    write_csv("rescue-v4-transfer.csv", rows)
    print(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["train", "evaluate"])
    if cli.parse_args().action == "train":
        train()
    else:
        evaluate()
