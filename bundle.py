"""Make deterministic, explicitly allow-listed public release archives."""

import csv
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from sources import ROOT, digest

DIST = ROOT / "dist"
CODE = [
    "LICENSE",
    "README.md",
    "pyproject.toml",
    "uv.lock",
    "protocol.json",
    "review.json",
    "sources.py",
    "blocks.py",
    "pairs.py",
    "audit.py",
    "registration.py",
    "controls.py",
    "pack.py",
    "verify.py",
    "reader.py",
    "score.py",
    "test_onesheet.py",
    "bundle.py",
    "quality.py",
    "blind_review.json",
    "canvases.py",
    "references.py",
    "mask_check.py",
    "v3_protocol.json",
    "v3_data.py",
    "v3_reader.py",
    "v3_score.py",
    "v3_overlap.py",
    "test_v3.py",
    "core_protocol.json",
    "selection_protocol.json",
    "background_protocol.json",
    "core_data.py",
    "core_export.py",
    "verify_core.py",
    "core_check.py",
    "core_gallery.py",
    "fresh.py",
    "core_score.py",
    "selector.py",
    "background.py",
    "test_core.py",
]


def archive(path, pairs, *, quickstart=False):
    with zipfile.ZipFile(path, "w") as out:
        for src, name in sorted(pairs, key=lambda pair: str(pair[1])):
            item = zipfile.ZipInfo(str(name))
            item.compress_type = (
                zipfile.ZIP_STORED
                if src.suffix in {".npz", ".png", ".parquet"}
                else zipfile.ZIP_DEFLATED
            )
            item.external_attr = 0o644 << 16
            if quickstart and src.name == "README.md":
                usage, _, _ = src.read_text().partition("## Evidence 1:")
                out.writestr(
                    item,
                    usage
                    + "See onesheet-code.zip for the complete evidence and figures. See LICENSE for attribution and terms.\\n",
                )
            else:
                out.writestr(item, src.read_bytes())
    with zipfile.ZipFile(path) as f:
        if f.testzip() is not None:
            raise ValueError(f"corrupt archive: {path}")
    print(path.name, path.stat().st_size, digest(path))


def reader_bundle():
    # Small enough to reuse: two labels per crop and deterministic tile keys,
    # not the raw CT or the 1.1 GB upstream pseudo-label archive.
    home = ROOT / "v3"
    plan = json.loads(Path("v3_protocol.json").read_text())
    names = [f"{a}-{s}.pt" for a in plan["arms"] for s in plan["seeds"]]
    names.extend(f"train-{s}.json" for s in plan["seeds"])
    files = [(home / "adapters" / n, Path("v3/adapters") / n) for n in names] + [
        (Path("LICENSE"), Path("v3/LICENSE")),
        (Path("v3_protocol.json"), Path("v3/v3_protocol.json")),
        (home / "train/tiles.json", Path("v3/crops/tiles.json")),
        (home / "test/cases.json", Path("v3/crops/cases.json")),
        (ROOT / "canvases/canvases.csv", Path("canvases/canvases.csv")),
    ]
    for part in ("train", "test"):
        files.append((home / part / "SHA256SUMS", Path("v3/crops") / f"{part}.sha256"))
    tiles = json.loads((home / "train/tiles.json").read_text())
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        for sid in sorted({t["sid"] for t in tiles}):
            source = np.load(home / "train" / f"{sid}.npy", mmap_mode="r")
            p = Path(tmp) / f"{sid}.npy"
            np.save(p, source[:, 21:])
            files.append((p, Path("v3/crops") / p.name))
        archive(DIST / "onesheet-v3.zip", files)


def core_bundle():
    home = ROOT / "consensus"
    pack = home / "pack"
    assets = [(pack / "SHA256SUMS", Path("consensus/pack/SHA256SUMS"))]
    for line in (pack / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split("  ", 1)
        p = pack / name
        if digest(p) != sha:
            raise ValueError(f"Core asset changed: {name}")
        assets.append((p, Path("consensus/pack") / name))
    assets.append((Path("LICENSE"), Path("consensus/pack/LICENSE")))
    archive(DIST / "onesheet-core.zip", assets)
    plan = json.loads(Path("core_protocol.json").read_text())
    names = [f"{a}-{s}.pt" for a in plan["arms"] for s in plan["seeds"]]
    names.extend(f"train-{s}.json" for s in plan["seeds"])
    models = [(home / "adapters" / n, Path("consensus/adapters") / n) for n in names]
    models.extend(
        [
            (Path("LICENSE"), Path("consensus/adapters/LICENSE")),
            (Path("core_protocol.json"), Path("consensus/adapters/core_protocol.json")),
            (home / "fresh/cases.json", Path("consensus/adapters/fresh.json")),
            (home / "fresh/SHA256SUMS", Path("consensus/adapters/fresh.sha256")),
        ]
    )
    archive(DIST / "onesheet-core-models.zip", models)


def main():
    DIST.mkdir(exist_ok=True)
    package = ROOT / "release"
    files = [
        s.split("  ", 1)[1] for s in (package / "SHA256SUMS").read_text().splitlines()
    ]
    archive(
        DIST / "onesheet-data.zip",
        [(package / n, Path("release") / n) for n in [*files, "SHA256SUMS"]]
        + [(Path(n), Path("release") / n) for n in ["LICENSE", "README.md"]],
        quickstart=True,
    )
    canvases = ROOT / "canvases"

    with (canvases / "canvases.csv").open() as f:
        masks = [row["sid"] + ".png" for row in csv.DictReader(f)]
    archive(
        DIST / "onesheet-native.zip",
        [(canvases / n, Path("canvases") / n) for n in [*masks, "canvases.csv"]]
        + [(Path(n), Path("canvases") / n) for n in ["LICENSE", "README.md"]],
        quickstart=True,
    )
    policy = json.loads(Path("protocol.json").read_text())
    names = [f"{a}-{s}" for a in policy["arms"] for s in policy["seeds"]]
    weights = [
        ROOT / "experiment" / (n + ext) for n in names for ext in (".pt", ".json")
    ]
    archive(
        DIST / "onesheet-weights.zip",
        [(p, p.relative_to(ROOT)) for p in weights]
        + [(Path("LICENSE"), Path("experiment/LICENSE"))],
    )
    reader_bundle()
    core_bundle()
    results = [
        p for p in Path("results").iterdir() if p.suffix in (".json", ".csv", ".png")
    ]
    archive(
        DIST / "onesheet-code.zip",
        [(p, Path("onesheet") / p) for p in [*map(Path, CODE), *results]],
    )
    sums = [f"{digest(p)}  {p.name}\n" for p in sorted(DIST.glob("onesheet-*.zip"))]
    (DIST / "SHA256SUMS").write_text("".join(sums))


if __name__ == "__main__":
    main()
