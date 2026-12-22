"""Prepare two evaluation-only kits after the frozen Halo inference run."""

import argparse
import json
from pathlib import Path

import numpy as np

from bench import ROOT, evaluate
from halo import HOME
from halo_score import digest

MINI = Path("data/mini")
SPLITS = [
    ("rescue_v3", Path("data/rescue/reader/test")),
    ("rescue_delta", Path("data/consensus/fresh")),
]


def pick(label, tiles):
    def support(pos):
        y, x = pos
        crop = label[y : y + 256, x : x + 256]
        return min(np.count_nonzero(crop == 1), np.count_nonzero(crop == 2))

    candidates = sorted((y + 64, x + 64) for y, x in tiles)
    pos = max(candidates, key=support)
    if not support(pos):
        raise ValueError("no chip with both classes")
    return pos


def link(source, dest, sha):
    if not dest.exists():
        dest.hardlink_to(source)
    if digest(dest) != sha:
        raise ValueError("changed benchmark array: " + str(dest))


def restore():
    """Link an extracted full benchmark into the original inference layout."""
    path = ROOT / "cases.json"
    if digest(path) != digest(Path("results/bench-cases.json")):
        raise ValueError("expected the full pinned benchmark")
    cases = {c["sid"]: c for c in json.loads(path.read_text())}
    for name, folder in SPLITS:
        spec = json.loads(Path(__file__).with_name(name + "_protocol.json").read_text())
        folder.mkdir(exist_ok=True, parents=True)
        for sid in spec["views"]:
            for kind, suffix, field in [
                ("ct", ".npy", "ct_sha256"),
                ("labels", "-labels.npy", "label_sha256"),
            ]:
                link(
                    ROOT / kind / (sid + ".npy"),
                    folder / (sid + suffix),
                    spec[field][sid],
                )
        out = folder / "cases.json"
        payload = [cases[sid] for sid in spec["views"]]
        if out.exists():
            if json.loads(out.read_text()) != payload:
                raise ValueError(f"refusing to overwrite an existing split: {out}")
        else:
            out.write_text(json.dumps(payload, indent=2) + "\n")


def main():
    full, mini = [], []
    for folder in [
        ROOT / "ct",
        ROOT / "labels",
        ROOT / "stock",
        ROOT / "argus",
        MINI / ROOT / "ct",
        MINI / ROOT / "labels",
    ]:
        folder.mkdir(parents=True, exist_ok=True)
    stock = json.loads(Path("results/rescue-delta.json").read_text())["views"]
    original = json.loads(Path("results/blank.json").read_text())["source_sha256"]
    for name, path in SPLITS:
        spec = json.loads(Path(__file__).with_name(name + "_protocol.json").read_text())
        cases = json.loads((path / "cases.json").read_text())
        if {c["sid"]: c["scroll"] for c in cases} != spec["views"] or len(cases) != len(
            spec["views"]
        ):
            raise ValueError("unexpected test set")
        for c in cases:
            sid = c["sid"]
            filename = sid + ".npy"
            source = path / filename
            label = path / (sid + "-labels.npy")
            common = {
                k: c[k]
                for k in ("sid", "scroll", "source", "segment", "labels", "meta_sha256")
                if k in c
            }
            if "label_sha256" in c:
                common["source_label_sha256"] = c["label_sha256"]
            link(source, ROOT / "ct" / filename, spec["ct_sha256"][sid])
            link(label, ROOT / "labels" / filename, spec["label_sha256"][sid])
            ref = np.load(label, mmap_mode="r")
            ct = np.load(source, mmap_mode="r")
            if (
                ct.shape != (17, *ref.shape)
                or ref.shape != tuple(c["shape"])
                or ct.dtype != np.uint8
                or ref.dtype != np.uint8
                or ref.max() > 2
            ):
                raise ValueError("wrong grid: " + sid)
            y, x = pick(ref, c["tiles"])
            a = ref[y : y + 256, x : x + 256]
            t = ct[:, y : y + 256, x : x + 256]
            if t.shape != (17, 256, 256) or not t.any():
                raise ValueError("missing CT: " + sid)
            cut = MINI / ROOT / "ct" / filename
            mask = MINI / ROOT / "labels" / filename
            np.save(cut, t)
            np.save(mask, a)
            mini.append(
                {
                    **common,
                    "shape": [256, 256],
                    "origin": [c["origin"][0] + y, c["origin"][1] + x],
                    "offset_yx": [y, x],
                    "n": int(np.count_nonzero(a)),
                    "ink": int((a == 2).sum()),
                    "ct_sha256": digest(cut),
                    "label_sha256": digest(mask),
                }
            )
            sha = stock[sid]["map_sha256"]["base"]
            link(HOME / "maps" / (sid + "-base.npy"), ROOT / "stock" / filename, sha)
            argus = Path("data/duet/argus/maps") / (sid + "-base.npy")
            argus_sha = original[sid][str(argus)]
            link(argus, ROOT / "argus" / filename, argus_sha)
            full.append(
                {
                    **common,
                    **{k: c[k] for k in ("origin", "tiles", "n", "ink", "shape")},
                    "ct_sha256": spec["ct_sha256"][sid],
                    "label_sha256": spec["label_sha256"][sid],
                    "stock_sha256": sha,
                    "argus_sha256": argus_sha,
                }
            )
    for dest, items in [(ROOT, full), (MINI / ROOT, mini)]:
        (dest / "cases.json").write_text(json.dumps(items, indent=2) + "\n")
        print(
            dest, len(items), sum(c["n"] for c in items), sum(c["ink"] for c in items)
        )
    baseline = evaluate(ROOT / "stock")
    expected = json.loads(Path("results/halo.json").read_text())
    for obj, rates in baseline["per_object"].items():
        if rates["stock"] != expected["per_object"][obj]["base"]:
            raise ValueError("stock metrics drifted on " + obj)
    Path("results/bench-stock.json").write_text(json.dumps(baseline, indent=2) + "\n")
    Path("results/bench-argus.json").write_text(
        json.dumps(evaluate(ROOT / "argus"), indent=2) + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--restore",
        action="store_true",
        help="Use an extracted Bench full instead of downloading CT",
    )
    if cli.parse_args().restore:
        restore()
    else:
        main()
