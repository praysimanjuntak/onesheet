"""Reproducible Reader V3 companion. No base weights, private data or full surface volumes."""

import json
import tempfile
from pathlib import Path

from bundle import DIST, READER_TRIAL, archive
from rescue_context import HOME, PLAN, RUN
from rescue_delta_score import DELTA, FRESH
from sources import digest
from v3_score import OUT

NAME = "onesheet-rescue-reader"


def main():
    DIST.mkdir(exist_ok=True, parents=True)
    fixed = [
        Path(f)
        for f in (
            "pyproject.toml",
            "uv.lock",
            "LICENSE",
            "v3_protocol.json",
            *READER_TRIAL,
            "blocks.py",
            "bundle.py",
            "sources.py",
            "controls.py",
            "core_data.py",
            "fresh.py",
            "v3_data.py",
            "v3_reader.py",
            "bench.py",
            "v3_score.py",
            "results/rescue-manifest.json",
            "results/rescue-transfer.json",
            "results/rescue-v3-fit.json",
            "data/v3/hf/SHA256SUMS",
        )
    ]
    fixed.extend(
        OUT / (name + suffix)
        for name in ("rescue-v3", "rescue-delta")
        for suffix in (".csv", ".json", ".png")
    )
    fixed.extend(RUN / "adapters" / name for name in DELTA["adapters"])
    fixed.append(RUN / "delta/adapters/delta-42.pt")
    fixed.extend(RUN / "scores" / (s + ".npz") for s in PLAN["views"])
    fixed.extend(
        RUN / "delta/scores" / (s + ".npz") for s in {**PLAN["views"], **DELTA["views"]}
    )
    dest = DIST / (NAME + ".zip")
    with tempfile.TemporaryDirectory(dir=DIST) as tmp:
        stage = Path(tmp)
        heading = "Reader V3 paired transfer"
        body = (
            Path("README.md")
            .read_text()
            .split("## " + heading + "\n", 1)[1]
            .split("\n## ", 1)[0]
        )
        (stage / "README.md").write_text(
            "# OneSheet Rescue\n\n## " + heading + "\n" + body + "\n"
        )
        pairs = [(p, p) for p in fixed] + [(stage / "README.md", Path("README.md"))]
        for source, spec in [(HOME / "test", PLAN), (FRESH, DELTA)]:
            folder = stage / source
            folder.mkdir(parents=True)
            cases = [
                c
                for c in json.loads((source / "cases.json").read_text())
                if c["sid"] in spec["views"]
            ]
            if {c["sid"]: c["scroll"] for c in cases} != spec["views"]:
                raise ValueError("unexpected test cases")
            (folder / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
            hashes = []
            for sid, sha in spec["label_sha256"].items():
                p = source / (sid + "-labels.npy")
                if digest(p) != sha:
                    raise ValueError("reference drift: " + str(p))
                pairs.append((p, p))
                hashes.append(f"{sha}  {p.name}\n")
            (folder / "SHA256SUMS").write_text("".join(hashes))
            pairs.extend((folder / f, source / f) for f in ["cases.json", "SHA256SUMS"])
        controls = [
            c
            for c in json.loads((OUT / "controls.json").read_text())
            if c["scroll"] in ("0841", "1447")
        ]
        (stage / "controls.json").write_text(json.dumps(controls, indent=2) + "\n")
        pairs.append((stage / "controls.json", OUT / "controls.json"))
        sums = stage / "SHA256SUMS"
        sums.write_text(
            "".join(f"{digest(p)}  {n}\n" for p, n in sorted(pairs, key=lambda t: t[1]))
        )
        pairs.append((sums, Path("SHA256SUMS")))
        archive(dest, [(p, Path(NAME) / n) for p, n in pairs])
    dest.with_suffix(".zip.sha256").write_text(f"{digest(dest)}  {dest.name}\n")


if __name__ == "__main__":
    main()
