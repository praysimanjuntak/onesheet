"""Build the downloadable Rescue sample and the offline 296-crop comparison."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from bundle import DIST
from duet_gallery import image_uri
from duet_panels import target
from rescue_data import SCORES, TRAIN
from rescue_review import SOURCE
from rescue_test_data import TEST
from rescue_v4 import ARMS, V4
from score import OUT
from sources import digest


def png(a):
    return image_uri(Image.fromarray(a))


def example_masks(y, labels):
    """Warm colors mark retained errors, never discarded labels or reference holes."""
    if np.any((labels > 0) & (y == 0)):
        raise ValueError("mask outside annotated support")
    pixels = np.array(target(labels))
    pixels[(y == 2) & (labels == 1)] = [255, 152, 82]
    pixels[(y == 1) & (labels == 2)] = [226, 143, 244]
    return png(pixels)


def sample():
    chosen = json.loads((OUT / "rescue-examples.json").read_text())
    manifest = json.loads((OUT / "rescue-manifest.json").read_text())["segments"]
    rows = []
    chips = []
    for sid, source in manifest.items():
        path = TRAIN / (sid + ".npz")
        if source["scroll"] != "0814" or digest(path) != source["chips_sha256"]:
            raise ValueError("unexpected training source")
        entries = [p for p in chosen if p["sid"] == sid]
        indices = [p["index"] for p in entries]
        with np.load(path) as data, np.load(V4 / path.name) as masks:
            np.testing.assert_array_equal(data["origin_yx"], masks["origin_yx"])
            a = {
                key: data[key][indices]
                for key in (
                    "ct",
                    "target",
                    "fine",
                    "micro",
                    "scores",
                    "conflicts",
                    "origin_yx",
                )
            }
            a.update({arm: masks[arm][indices] for arm in ARMS})
        for i, ex in enumerate(entries):
            chip = {k: v[i] for k, v in a.items()}
            assert chip["origin_yx"].tolist() == [ex["row"], ex["col"]]
            control, filtered = (chip[m] for m in ARMS)
            np.testing.assert_array_equal(
                np.bincount(control.ravel(), minlength=3),
                np.bincount(filtered.ravel(), minlength=3),
            )
            chips.append(chip)
            rows.append(
                {
                    **ex,
                    "obj": "0814",
                    "ink": int((control == 2).sum()),
                    "blank": int((control == 1).sum()),
                    "swaps": int(((control == 0) & (filtered > 0)).sum()),
                    "layers": [png(x) for x in chip["ct"]],
                    "panels": [
                        png(chip["scores"][2]),
                        png(chip["fine"]),
                        image_uri(target(control)),
                        image_uri(target(filtered)),
                    ],
                    "micro": png(chip["micro"]),
                }
            )
    assert len(chips) == 6 and len({(p["sid"], p["index"]) for p in rows}) == 6
    arrays = {k: np.stack([a[k] for a in chips]) for k in chips[0]}
    for key in ("sid", "stratum", "index"):
        arrays[key] = np.array([p[key] for p in rows])
    arrays["score_names"] = np.array(SCORES)
    path = DIST / "onesheet-rescue-sample.npz"
    np.savez_compressed(path, **arrays)
    with np.load(path, allow_pickle=False) as saved:
        for k, v in arrays.items():
            np.testing.assert_array_equal(saved[k], v)
    return rows, path


def evaluation():
    pins = json.loads(SOURCE.read_text())
    summary = json.loads((OUT / "rescue-review.json").read_text())["views"]
    examples = []
    for case in json.loads((TEST / "sources.json").read_text()):
        sid = case["sid"]
        ct, review, flags = [
            TEST / (sid + s) for s in (".npz", "-review.npz", "-flags.npz")
        ]
        if digest(ct) != case["sha256"] or digest(review) != pins[sid]["sha256"]:
            raise ValueError("changed public comparison input")
        with np.load(ct) as source, np.load(review) as maps, np.load(flags) as removed:
            origin = source["origin_yx"]
            for array in [maps, removed]:
                np.testing.assert_array_equal(array["origin_yx"], origin)
            labels, v4, fine = source["label"], maps["v4"], maps["fine"]
            valid = (
                (labels != 0)
                & (maps["reader"] > 0)
                & (maps["argus"] > 0)
                & (v4 > 0)
                & (fine > 0)
            )
            base = np.where(valid, 1 + (v4 >= 128), 0).astype("u1")
            masks = []
            for name in ARMS:
                omitted = removed[name]
                if np.any((omitted > 0) & (omitted != base)):
                    raise ValueError("excluded label is not a V4 proposal")
                masks.append(np.where(omitted > 0, 0, base))
        for code in (1, 2):
            np.testing.assert_array_equal(*[(a == code).sum((1, 2)) for a in masks])
        truth = summary[sid]["all"]
        assert int(valid.sum()) == truth["support"]
        assert int(valid.sum() - np.count_nonzero(masks[0])) == truth["budget"]
        errors = []
        for name, mask in zip(ARMS, masks, strict=True):
            e = ((mask != 0) & (mask != labels)).sum((1, 2))
            assert e.sum() == truth["errors"] - truth["methods"][name]["found"]
            errors.append(e)
        for k, (y, x) in enumerate(origin):
            c = masks[0][k]
            examples.append(
                {
                    "sid": sid,
                    "obj": case["scroll"],
                    "row": int(y),
                    "col": int(x),
                    "ink": int((c == 2).sum()),
                    "blank": int((c == 1).sum()),
                    "budget": int(valid[k].sum() - np.count_nonzero(c)),
                    "errors": [int(e[k]) for e in errors],
                    "reference": image_uri(target(labels[k])),
                    "panels": [
                        png(v4[k]),
                        png(fine[k]),
                        *[example_masks(labels[k], a[k]) for a in masks],
                    ],
                }
            )
    if (
        len(examples) != 296
        or len({(r["sid"], r["row"], r["col"]) for r in examples}) != 296
    ):
        raise ValueError("missing or duplicate test chip")
    return sorted(examples, key=lambda p: -p["budget"])


def main():
    DIST.mkdir(exist_ok=True, parents=True)
    train, path = sample()
    payload = json.dumps(
        {"train": train, "test": evaluation()}, separators=(",", ":"), allow_nan=False
    ).replace("<", "\\u003c")
    template = Path(__file__).with_name("rescue.html.in").read_text()
    page = DIST / "onesheet-rescue.html"
    page.write_text(template.replace("/*RESCUE_DATA*/", payload))
    for f in (path, page):
        sha = digest(f)
        f.with_suffix(f.suffix + ".sha256").write_text(f"{sha}  {f.name}\n")
        print(f.name, f.stat().st_size, sha)


if __name__ == "__main__":
    main()
