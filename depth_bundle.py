"""Incremental v0.5 downloads. Never rebuild or overwrite the v0.4 archives."""

import tempfile
from pathlib import Path

from bundle import archive
from depth_data import PROFILES, TARGETS
from depth_external import DEST
from depth_rays import HOME
from duet import PACK, SCROLLS
from sources import digest

DIST = HOME / "dist"


def build(name, files, heading):
    doc = Path("README.md").read_text()
    section = doc.split("## " + heading + "\n", 1)[1].split("\n## ", 1)[0]
    with tempfile.TemporaryDirectory(dir=HOME) as tmp:
        intro = Path(tmp) / "README.md"
        intro.write_text(
            "# "
            + heading
            + "\n"
            + section
            + "\n\nSource and commands: https://github.com/praysimanjuntak/onesheet/tree/v0.5.0\nSee LICENSE for data attribution and terms.\n"
        )
        payload = [(p, p) for p in files] + [
            (intro, Path("README.md")),
            (Path("LICENSE"), Path("LICENSE")),
        ]
        sums = Path(tmp) / "SHA256SUMS"
        sums.write_text("".join(f"{digest(src)}  {dst}\n" for src, dst in payload))
        archive(
            DIST / (name + ".zip"),
            [
                (src, Path(name) / p)
                for src, p in [*payload, (sums, Path("SHA256SUMS"))]
            ],
        )


def main():
    DIST.mkdir(parents=True, exist_ok=True)
    build(
        "onesheet-native-stos",
        [TARGETS / n for n in ("soft.parquet", "soft.json", "cubes.csv")],
        "Native STOS for 8–9 µm CT",
    )
    plan = Path("depth_protocol.json")
    replay = [
        Path(n)
        for n in (
            "pyproject.toml",
            "uv.lock",
            "protocol.json",
            "sources.py",
            "blocks.py",
            "bundle.py",
            "pack.py",
            "pairs.py",
            "score.py",
            "normals.py",
            "profile_probe.py",
            "depth_rays.py",
            "depth_data.py",
        )
    ]
    build(
        "onesheet-depth",
        [
            TARGETS / n
            for n in (
                "entry.parquet",
                "entry.json",
                "depth.parquet",
                "depth.json",
                "alignment.parquet",
                "cubes.csv",
            )
        ]
        + [plan, PROFILES / "calibration.json"],
        "Matched depth trial",
    )
    build(
        "onesheet-rays",
        [
            PROFILES / n
            for n in ("train.npz", "test.npz", "sites.json", "calibration.json")
        ]
        + replay
        + [plan, Path("results/depth-models.json")]
        + [
            Path(n)
            for n in (
                "depth_score.py",
                "bench.py",
                "controls.py",
                "v3_data.py",
                "v3_score.py",
                "v3_protocol.json",
            )
        ],
        "Training on signed CT profiles",
    )
    files = [DEST / (s + ".npz") for s in SCROLLS]
    files.extend(
        PACK / (s + suffix)
        for s in SCROLLS
        for suffix in (".parquet", "-queries.npz", "-ct.json")
    )
    build(
        "onesheet-rays-duet",
        files
        + replay
        + [
            Path(n)
            for n in (
                "ct_boxes.py",
                "depth_duet.py",
                "depth_external.py",
                "duet.py",
                "duet_score.py",
                "duet_protocol.json",
            )
        ]
        + [
            PACK / "surfaces.json",
            Path("depth_duet_protocol.json"),
            PROFILES / "calibration.json",
            Path("results/depth-models.json"),
        ],
        "Paired native evaluation profiles",
    )
    (DIST / "SHA256SUMS").write_text(
        "".join(f"{digest(p)}  {p.name}\n" for p in sorted(DIST.glob("onesheet-*.zip")))
    )


if __name__ == "__main__":
    main()
