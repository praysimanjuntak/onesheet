"""Build the v0.7 training and native STOS downloads, excluding raw CT blocks."""

from pathlib import Path

from duet import HOME as DUET
from duet import PACK, SCROLLS
from gap_data import HOME, MANIFEST, PLAN, PROTOCOL, TARGETS
from gap_stos import STOS
from matched_bundle import build
from pack import PACK as ORIGINAL
from score import OUT

VERSION = "v0.7.0"


def main():
    shared = [Path(PROTOCOL.name), OUT / "gap-support.csv", OUT / "gap-consumer.json"]
    native = [
        STOS / (arm + ext) for arm in PLAN["arms"] for ext in (".json", ".parquet")
    ]
    build(HOME, "onesheet-gap-stos", shared + native, "Four matched STOS arms", VERSION)
    files = shared + [
        TARGETS,
        MANIFEST,
        ORIGINAL / "provenance.json",
        PACK / "surfaces.json",
        Path("pyproject.toml"),
        Path("uv.lock"),
        Path("protocol.json"),
        Path("matched_protocol.json"),
        Path("duet_protocol.json"),
    ]
    files.extend(
        Path(name + ".py")
        for name in (
            "blocks",
            "ct_boxes",
            "depth_data",
            "depth_external",
            "depth_rays",
            "duet",
            "duet_score",
            "matched_ct",
            "matched_labels",
            "matched_score",
            "matched_panels",
            "pack",
            "pairs",
            "reader",
            "score",
            "sources",
            "split74",
            "verify_depth",
            "gap_sampling",
            "gap_data",
            "gap_reader",
            "gap_stos",
            "gap_score",
            "gap_panels",
            "test_gap",
        )
    )
    for obj in SCROLLS:
        files.extend(
            [
                HOME / f"{obj}-logits.npz",
                DUET / f"{obj}-volume.json",
                PACK / f"{obj}-queries.npz",
                PACK / f"{obj}.parquet",
            ]
        )
    files.extend(
        HOME / f"{arm}-{seed}.pt"
        for arm in ["pretrain", *PLAN["arms"]]
        for seed in PLAN["seeds"]
    )
    files.extend(
        OUT / ("gap-" + suffix)
        for suffix in (
            "fit.json",
            "transfer.csv",
            "transfer.json",
            "comparison.png",
            "cells.json",
            "examples.png",
            "examples.json",
        )
    )
    build(HOME, "onesheet-gaps", files, "CT-checked gap training", VERSION)


if __name__ == "__main__":
    main()
