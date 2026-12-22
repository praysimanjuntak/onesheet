"""Build an offline evaluation kit; no CT, training labels, adapters or reader weights."""

import json
import tempfile
from pathlib import Path

from blank_selection import PLAN
from bundle import DIST, archive, members
from pack import write_json
from score import DATA, OUT
from sources import digest

NAME = "onesheet-blankcheck"


def main():
    DIST.mkdir(parents=True, exist_ok=True)
    fixed = [
        Path(p)
        for p in (
            "LICENSE",
            "pyproject.toml",
            "uv.lock",
            "blank_protocol.json",
            "v3_protocol.json",
            "duet_protocol.json",
            "protocol.json",
            "score.py",
            "sources.py",
            "pack.py",
            "blank_selection.py",
            "blank_score.py",
            "blank_panels.py",
            "test_blank.py",
        )
    ]
    fixed.extend(
        OUT / s
        for s in (
            "blank.json",
            "blank.csv",
            "blank-examples.png",
            "blank-examples.json",
        )
    )
    inputs = json.loads((OUT / "blank.json").read_text())["source_sha256"]
    files = members(fixed)
    pinned = {}
    dest = DIST / f"{NAME}.zip"
    with tempfile.TemporaryDirectory(dir=DIST) as temp:
        staging = Path(temp)
        heading = "BlankCheck: which blank labels hide ink?"
        body = (
            Path("README.md")
            .read_text()
            .split(f"## {heading}\n", 1)[1]
            .split("\n## ", 1)[0]
        )
        doc = staging / "README.md"
        doc.write_text(f"# {heading}\n{body}")
        files.append((doc, Path(doc.name)))
        for root in (DATA / "v3/test", DATA / "consensus/fresh"):
            cases, checks = [], []
            for c in json.loads((root / "cases.json").read_text()):
                sid = c["sid"]
                if sid not in PLAN["views"].get(c["scroll"], []):
                    continue
                ref = root / f"{sid}-labels.npy"
                paths = [ref] + [
                    DATA / "duet" / d / f"{sid}-base.npy"
                    for d in ("maps", "argus/maps")
                ]
                pins = inputs.pop(sid)
                if set(pins) != {str(p) for p in paths}:
                    raise ValueError(f"unexpected scoring inputs: {sid}")
                pinned.update(pins)
                files.extend((p, p) for p in paths)
                checks.append(f"{pins[str(ref)]}  {ref.name}\n")
                cases.append(c)
            folder = staging / root
            folder.mkdir(parents=True)
            write_json(folder / "cases.json", cases)
            (folder / "SHA256SUMS").write_text("".join(checks))
            files.extend((folder / f, root / f) for f in ("cases.json", "SHA256SUMS"))
        if inputs:
            raise ValueError("missing scored input")
        manifest = staging / "SHA256SUMS"
        with manifest.open("w") as f:
            for src, dst in files:
                checksum = digest(src)
                if checksum != pinned.get(str(dst), checksum):
                    raise ValueError(f"inputs changed since scoring: {dst}")
                f.write(f"{checksum}  {dst}\n")
        files.append((manifest, Path(manifest.name)))
        archive(dest, [(src, Path(NAME) / dst) for src, dst in files])
    dest.with_suffix(".zip.sha256").write_text(f"{digest(dest)}  {dest.name}\n")


if __name__ == "__main__":
    main()
