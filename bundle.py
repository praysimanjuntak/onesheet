"""Make deterministic, explicitly allow-listed public release archives."""

import csv
import json
import zipfile
from pathlib import Path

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
