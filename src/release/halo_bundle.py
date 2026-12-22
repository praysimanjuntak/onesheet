"""Build isolated Halo training, evaluation and replay archives from public inputs."""

import json
from pathlib import Path

from bench import ROOT
from bench_data import MINI
from bundle import DIST, source_file
from halo import HOME, MANIFEST, PLAN, PROTOCOL
from halo_score import MODELS, SCORES, digest
from rescue_bundle import build

RESULTS = Path("results")
LICENSE = Path("LICENSE")


def benchmark(edition):
    mini = edition != "full"
    prefix = MINI if mini else Path(".")
    name = "onesheet-bench-" + edition if mini else "onesheet-bench"
    folder = prefix / ROOT
    protocol = Path("bench_protocol.json")
    files = [LICENSE, Path("bench.py"), protocol]
    if mini:
        methods = list(json.loads(source_file(protocol).read_text())["models"])
        files.extend(
            [
                Path("bench_lite.py"),
                RESULTS / "bench-mini.png",
                RESULTS / "bench-lite.json",
            ]
        )
    else:
        methods = ["stock", "argus"]
        files.extend([RESULTS / "bench-stock.json", RESULTS / "bench-argus.json"])
    if edition == "pairs":
        methods += [m + "_fp32" for m in methods]
        files.extend(
            Path(p)
            for p in (
                "bench_precision.py",
                "bench_precision_protocol.json",
                "bench_onnx.py",
            )
        )
        files.extend(
            RESULTS / p
            for p in (
                "bench-precision.json",
                "bench-precision.png",
                "bench-errors.png",
                "bench-fp32-runtime.json",
                "bench-onnx-fp32.npy",
                "bench-onnx.json",
            )
        )
    members = [ROOT / "cases.json"]
    for c in json.loads((folder / "cases.json").read_text()):
        for part in ["ct", "labels", *methods]:
            path = ROOT / part / (c["sid"] + ".npy")
            key = "label_sha256" if part == "labels" else part + "_sha256"
            if key in c and digest(prefix / path) != c[key]:
                raise ValueError("unexpected content: " + str(path))
            members.append(path)
    build(
        name,
        ["Bench Mini", "FP32 and INT8 pairs"]
        if edition == "pairs"
        else ["Bench Mini" if mini else "Bench full"],
        files,
        [(prefix / p, p) for p in members],
    )


def main():
    DIST.mkdir(exist_ok=True, parents=True)
    train = [
        LICENSE,
        Path("halo.py"),
        MANIFEST,
        Path(PROTOCOL.name),
        RESULTS / "halo.png",
    ]
    segments = json.loads(MANIFEST.read_text())["segments"]
    for sid in PLAN["centers"]:
        path = HOME / (sid + ".npz")
        if digest(path) != segments[sid]["sha256"]:
            raise ValueError("training shard mismatch")
        train.append(path)
    build("onesheet-halo", ["Halo training data"], train, [])
    benchmark("mini")
    benchmark("pairs")
    files = [
        LICENSE,
        Path("bench.py"),
        Path("halo.py"),
        Path("halo_score.py"),
        Path("v3_reader.py"),
        Path("v3_protocol.json"),
        Path(PROTOCOL.name),
        MANIFEST,
        RESULTS / "halo.csv",
        RESULTS / "halo.json",
        RESULTS / "halo-fit.json",
    ]
    for name, sha in PLAN["pins"].items():
        if digest(source_file(Path(name))) != sha:
            raise ValueError("changed protocol or baseline")
        files.append(Path(name))
    report = json.loads((RESULTS / "halo.json").read_text())
    fit = json.loads((RESULTS / "halo-fit.json").read_text())
    if fit["data_sha256"] != digest(MANIFEST) or report["fit_sha256"] != digest(
        RESULTS / "halo-fit.json"
    ):
        raise ValueError("training provenance mismatch")
    adapters = {p: sha for r in fit["runs"] for p, sha in r["adapters"].items()}
    for model in MODELS[1:]:
        p = HOME / "adapters" / (model + ".pt")
        if digest(p) != adapters[p.name]:
            raise ValueError("adapter mismatch")
        files.append(p)
    for spec, folder in [
        ("rescue_v3", Path("data/rescue/reader/test")),
        ("rescue_delta", Path("data/consensus/fresh")),
    ]:
        for sid, sha in json.loads(
            source_file(Path(spec + "_protocol.json")).read_text()
        )["label_sha256"].items():
            label = folder / (sid + "-labels.npy")
            path = SCORES / (sid + ".npz")
            if (
                digest(label) != sha
                or digest(path) != report["sources"][sid]["scores_sha256"]
            ):
                raise ValueError("evaluation drift: " + sid)
            files.extend([path, label])
    build("onesheet-halo-reader", ["Halo Reader V3 trial"], files, [])
    benchmark("full")


if __name__ == "__main__":
    main()
