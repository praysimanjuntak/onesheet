"""Recover the five native V3 transfer inputs; never train on these views."""

import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile

from controls import HF1447
from sources import digest, fetch, session
from v3_data import HOME, fill, surface

PLAN = json.loads(Path(__file__).with_name("rescue_v3_protocol.json").read_text())
RUN = Path("data/rescue/reader")
TEST = RUN / "test"


def prepare():
    source = HOME / "test"
    cases = [
        r
        for r in json.loads((source / "cases.json").read_text())
        if r["sid"] in PLAN["views"]
    ]
    if {r["sid"]: r["scroll"] for r in cases} != PLAN["views"] or len(cases) != len(
        PLAN["views"]
    ):
        raise ValueError("expected five public native evaluation views")
    pins = {
        k: v
        for v, k in (
            line.split() for line in (source / "SHA256SUMS").read_text().splitlines()
        )
    }
    checks = fetch(
        HF1447 + "SHA256SUMS",
        HOME / "hf/SHA256SUMS",
        "76f37ad3fea5852d5314dede7efd391b88d66474b42aed5bc395ddcc7a9abcab",
    )
    hashes = {
        k: v for v, k in (line.split() for line in checks.read_text().splitlines())
    }
    TEST.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(8) as pool:
        for case in cases:
            sid = case["sid"]
            label = source / (sid + "-labels.npy")
            if digest(label) != pins[label.name]:
                raise ValueError("changed reference: " + sid)
            dest = TEST / label.name
            if not dest.exists():
                dest.hardlink_to(label)
            if digest(dest) != pins[label.name]:
                raise ValueError("changed evaluation link: " + sid)
            path = TEST / (sid + ".npy")
            if not path.exists():
                ct = np.empty((17, *case["shape"]), "u1")
                if case["scroll"] == "1447":
                    layers(pool, case, hashes, ct)
                else:
                    url = case["source"]
                    response = session().get(url + "/0/.zarray", timeout=30)
                    response.raise_for_status()
                    shape = response.json()["shape"]
                    if shape[0] != 28:
                        raise ValueError("wrong CT depth")
                    fill(pool, surface(url, shape), ct, *case["origin"], 6)
                tmp = path.with_suffix(".part.npy")
                np.save(tmp, ct)
                del ct
                if digest(tmp) != PLAN["ct_sha256"][sid]:
                    raise ValueError("changed or misaligned CT: " + sid)
                tmp.replace(path)
            elif digest(path) != PLAN["ct_sha256"][sid]:
                raise ValueError("cached CT mismatch: " + sid)
            print(sid, "CT verified", path.stat().st_size, flush=True)
    (TEST / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")


def layers(pool, case, hashes, ct):
    y, x = case["origin"]
    h, w = case["shape"]

    def read_layer(i):
        key = f"{case['sid']}/layers/{20 - i:02d}.tif"
        with tempfile.TemporaryDirectory(dir=TEST) as tmp:
            image = tifffile.imread(
                fetch(HF1447 + key, Path(tmp) / "layer.tif", hashes[key])
            )
            if image.dtype != np.uint8:
                raise ValueError("expected native uint8 render")
            ct[i] = image[y : y + h, x : x + w]

    list(pool.map(read_layer, range(len(ct))))


if __name__ == "__main__":
    prepare()
