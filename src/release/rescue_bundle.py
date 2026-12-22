"""Release only the pinned Rescue inputs, outputs and their replay dependencies."""

import json
import tempfile
from pathlib import Path

from blank_score import inputs
from bundle import CODE, DIST, archive, members
from pack import write_json
from rescue_data import CACHE, HOME, PLAN, TRAIN
from rescue_reference import REF
from rescue_review import REPLICATION, SID
from rescue_targets import ARMS, TARGETS
from rescue_test_data import PLAN as CT_PLAN
from rescue_test_data import TEST
from rescue_v4 import ARMS as V4_ARMS
from rescue_v4 import V4
from score import DATA, OUT
from sources import SRC, digest


def build(name, headings, files, staged):
    path = DIST / (name + ".zip")
    readme = Path("README.md").read_text()
    with tempfile.TemporaryDirectory(dir=DIST) as tmp:
        root = Path(tmp)
        doc = root / "README.md"
        doc.write_text(
            "# OneSheet\n\n"
            + "\n".join(
                "## "
                + h
                + "\n"
                + readme.split("## " + h + "\n", 1)[1].split("\n## ", 1)[0]
                for h in headings
            )
        )
        pairs = members(files) + staged + [(doc, Path("README.md"))]
        if len(pairs) != len({p for _, p in pairs}):
            raise ValueError("duplicate release member")
        manifest = root / "SHA256SUMS"
        manifest.write_text(
            "".join(
                f"{digest(src)}  {dest}\n"
                for src, dest in sorted(pairs, key=lambda pair: pair[1])
            )
        )
        archive(
            path,
            [
                (p, Path(name) / dst)
                for p, dst in [*pairs, (manifest, Path(manifest.name))]
            ],
        )
    path.with_suffix(".zip.sha256").write_text(f"{digest(path)}  {path.name}\n")


def scoring_files(root):
    """Only include cases in the pinned eight-view score comparison."""
    pins = json.loads((OUT / "blank.json").read_text())["source_sha256"]
    files, staged = [], []
    for _, sid, maps, ref, _ in inputs():
        if {str(p): digest(p) for p in (*maps, ref)} != pins.pop(sid):
            raise ValueError(f"changed evaluation view: {sid}")
        files.extend([*maps, ref])
    if pins:
        raise ValueError("missing evaluation view")
    for folder in (DATA / "v3/test", DATA / "consensus/fresh"):
        refs = [p for p in files if p.parent == folder]
        cases = [
            c
            for c in json.loads((folder / "cases.json").read_text())
            if folder / (c["sid"] + "-labels.npy") in refs
        ]
        stage = root / folder
        stage.mkdir(parents=True)
        write_json(stage / "cases.json", cases)
        (stage / "SHA256SUMS").write_text(
            "".join(f"{digest(p)}  {p.name}\n" for p in refs)
        )
        staged.extend((stage / f, folder / f) for f in ("cases.json", "SHA256SUMS"))
    return files, staged


def main():
    DIST.mkdir(parents=True, exist_ok=True)
    ids = [s[:14] for s in PLAN["segments"]]
    targets = [
        Path(f)
        for f in (
            "LICENSE",
            "pyproject.toml",
            "uv.lock",
            "sources.py",
            "blocks.py",
            "canvases.py",
            "rescue_protocol.json",
            "rescue_review_protocol.json",
            "rescue_replication_protocol.json",
        )
    ]
    targets += [
        folder / name
        for folder in (TRAIN, *(V4 / arm for arm in V4_ARMS))
        for name in ("canvases.csv", *[s + ".png" for s in ids])
    ]
    targets += [
        TARGETS / (a + suffix) for a in ARMS for suffix in (".json", ".parquet")
    ]
    targets += [TARGETS / "alignment.npz"]
    targets += [
        OUT / ("rescue-" + f)
        for f in (
            "chips.csv",
            "manifest.json",
            "consumer.json",
            "groups.csv",
            "targets.json",
            "v4.json",
            "checks.json",
            "v4-transfer.csv",
            "review.json",
            "reference.csv",
        )
    ]
    title = "Rescue training targets"
    build("onesheet-rescue-targets", [title], targets, [])
    files = list(targets)
    files += [
        Path(p)
        for p in CODE
        if (p.startswith("rescue_") or p in {"verify_rescue.py", "test_rescue.py"})
        and Path(p) not in files
    ]
    files += [
        Path(k + ".py")
        for k in (
            "bench",
            "blank_score",
            "blank_selection",
            "bundle",
            "controls",
            "core_check",
            "core_data",
            "ct_boxes",
            "depth_data",
            "depth_external",
            "depth_rays",
            "duet",
            "duet_panels",
            "gap_data",
            "gap_sampling",
            "gap_stos",
            "mask_check",
            "matched_ct",
            "matched_labels",
            "pack",
            "pairs",
            "references",
            "score",
            "selector",
            "split74",
            "v3_data",
            "v3_score",
            "verify_depth",
        )
    ]
    files += [
        Path(k + ".json")
        for k in (
            "protocol",
            "v3_protocol",
            "blank_protocol",
            "duet_protocol",
            "gap_protocol",
            "matched_protocol",
            "selection_protocol",
            "review",
            "blind_review",
        )
    ]
    files += [
        p / (s + tail)
        for p in (TRAIN, V4)
        for s in ids
        for tail in (".npz", "-extra.npz")
    ]
    files += [
        CACHE / s / f for s in ids for f in ("x.tif", "y.tif", "z.tif", "meta.json")
    ]
    files += [
        SRC / "manifest.csv",
        DIST / "onesheet-0814.zip",
        OUT / "native-packs.json",
        OUT / "blank.json",
        REF / "sources.json",
        TEST / "sources.json",
        TEST / "review.json",
    ]
    files += [
        HOME / "weights" / f"{a}-{seed}.pt" for a in ARMS for seed in CT_PLAN["seeds"]
    ]
    files += [
        TEST / (sid + ext)
        for sid in [SID, *REPLICATION]
        for ext in (".npz", "-review.npz", "-flags.npz")
    ]
    files += [OUT / f"rescue-review-{sid}.png" for sid in [SID, *REPLICATION]]
    files += [
        OUT / ("rescue-" + name)
        for name in (
            "model.json",
            "summary.json",
            "review.csv",
            "ct-fit.json",
            "reference.png",
            "reference.json",
            "examples.png",
            "examples.json",
            "transfer.json",
            "transfer.csv",
            "transfer.png",
            "ct.json",
            "ct.csv",
            "ct.png",
        )
    ]
    references = json.loads((REF / "sources.json").read_text())
    for spec in references:
        seg = spec["segment"]
        files.append(REF / (seg[:14] + ".npz"))
        for label in ("supervision", "inklabels"):
            files.extend(
                SRC / "references" / seg / (label + ".zarr/0") / key
                for key in ("zarr.json", "c/0/0")
            )
    with tempfile.TemporaryDirectory(dir=DIST) as d:
        root = Path(d)
        inputs_, staged = scoring_files(root)
        view = next(
            r
            for r in json.loads((OUT / "selection.json").read_text())
            if r["object"] == "0009B"
        )
        for label in ("supervision", "validation", "inklabels"):
            files.extend(
                DATA / "consensus" / view["segment"] / (label + ".zarr/0") / key
                for key in ("zarr.json", "c/0/0")
            )
        ref_ids = {r["segment"] for r in references}
        write_json(
            root / "references.json",
            [
                r
                for r in json.loads((OUT / "references.json").read_text())
                if r["segment"] in ref_ids
            ],
        )
        write_json(root / "selection.json", [view])
        staged.extend(
            (root / f, OUT / f) for f in ("selection.json", "references.json")
        )
        build("onesheet-rescue", ["OneSheet Rescue", title], files + inputs_, staged)


if __name__ == "__main__":
    main()
