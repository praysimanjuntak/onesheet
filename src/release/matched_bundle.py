"""Self-contained 3D training, evaluation and a smaller STOS-only download."""

import json
import tempfile
from pathlib import Path

from bundle import archive, members, source_file
from duet import PACK, SCROLLS
from pack import PACK as ORIGINAL
from pack import write_json
from sources import ROOT, digest

HOME = ROOT / "matched"
NAME = "onesheet-matched-3d"
STOS = "onesheet-matched-stos"


def main():
    protocol = json.loads(source_file(Path("matched_protocol.json")).read_text())
    write_json(
        Path("results/matched-hashes.json"),
        {f"{name}.npy": digest(HOME / f"{name}.npy") for name in ("train", *SCROLLS)},
    )
    # An allow-list: never distribute unrelated checkout state or the source masks.
    files = [
        Path(n)
        for n in (
            "pyproject.toml",
            "uv.lock",
            "matched_protocol.json",
            "protocol.json",
            "duet_protocol.json",
            "matched_reader.py",
            "matched_score.py",
            "matched_ct.py",
            "matched_offline.py",
            "matched_panels.py",
            "matched_labels.py",
            "matched_stos.py",
            "test_matched.py",
            "test_matched_offline.py",
            "depth_data.py",
            "verify_depth.py",
            "depth_rays.py",
            "depth_external.py",
            "split74.py",
            "sources.py",
            "pack.py",
            "blocks.py",
            "pairs.py",
            "duet.py",
            "duet_score.py",
            "score.py",
            "ct_boxes.py",
        )
    ]
    targets = [HOME / "stos" / "cubes.csv", Path("results/matched-consumer.json")]
    targets.extend(
        HOME / "stos" / (arm + suffix)
        for arm in protocol["arms"]
        for suffix in (".parquet", ".json")
    )
    build(HOME, STOS, targets, "Matched STOS targets", "v0.6.0")
    files.extend(targets)
    files.extend(
        [
            ORIGINAL / "provenance.json",
            ROOT / "canvases/canvases.csv",
            PACK / "surfaces.json",
        ]
    )
    files.extend(HOME / n for n in ("points.npz", "train.npy"))
    files.extend(
        HOME / f"{arm}-{seed}.pt"
        for arm in protocol["arms"]
        for seed in protocol["seeds"]
    )
    for obj in SCROLLS:
        files.append(HOME / f"{obj}-logits.npz")
        files.append(HOME / f"{obj}-voxels.bin")
        files.extend(
            PACK / (obj + suffix) for suffix in (".parquet", "-queries.npz", "-ct.json")
        )
    files.extend(
        Path("results") / n
        for n in (
            "matched-support.csv",
            "matched-fit.json",
            "matched-transfer.csv",
            "matched-transfer.json",
            "matched-comparison.png",
            "matched-cells.json",
            "matched-hashes.json",
        )
    )
    build(HOME, NAME, files, "Native 3D matched training", "v0.6.0")


def build(folder, name, files, heading, version):
    out = folder / (name + ".zip")
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        doc = Path(tmp) / "README.md"
        body = (
            Path("README.md")
            .read_text()
            .split("## " + heading + "\n", 1)[1]
            .split("\n## ", 1)[0]
        )
        doc.write_text(
            "# "
            + heading
            + "\n"
            + body
            + f"\n\nFull source: https://github.com/praysimanjuntak/onesheet/tree/{version}\nSee LICENSE for data attribution and terms.\n"
        )
        payload = members([Path("LICENSE"), *files]) + [(doc, Path("README.md"))]
        sums = Path(tmp) / "SHA256SUMS"
        sums.write_text("".join(f"{digest(src)}  {dst}\n" for src, dst in payload))
        archive(
            out,
            [
                (src, Path(name) / dst)
                for src, dst in [*payload, (sums, Path("SHA256SUMS"))]
            ],
        )
    out.with_suffix(".zip.sha256").write_text(f"{digest(out)}  {out.name}\n")


if __name__ == "__main__":
    main()
