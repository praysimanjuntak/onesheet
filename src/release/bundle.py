"""Make deterministic, explicitly allow-listed public release archives."""

import csv
import json
import shutil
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
    "field_protocol.json",
    "field.py",
    "field_infer.py",
    "field_score.py",
    "field_panels.py",
    "field_bundle.py",
    "rectina_protocol.json",
    "placement_protocol.json",
    "rectina.py",
    "rectina_counts.py",
    "rectina_reader.py",
    "robust_mad.py",
    "lite_tile.py",
    "placement.py",
    "align_protocol.json",
    "align.py",
    "share_protocol.json",
    "share.py",
    "union_protocol.json",
    "union.py",
    "test_rectina_counts.py",
    "test_robust_mad.py",
    "test_placement.py",
    "portability_protocol.json",
    "portable_build.py",
    "portable_run.py",
    "portable_check.py",
    "portable_score.py",
    "portable_trace.py",
    "portable_swap.py",
    "portable_noise.py",
    "shift_protocol.json",
    "shift.py",
    "shift_trial.py",
    "shift_score.py",
    "fusion_protocol.json",
    "fusion_native_protocol.json",
    "fusion_native.py",
    "fusion_reader.py",
    "fusion.py",
    "fusion_data.py",
    "fusion_score.py",
    "test_field.py",
    "test_shift.py",
    "bench.py",
    "bench_protocol.json",
    "bench_data.py",
    "bench_lite.py",
    "bench_panels.py",
    "bench_precision.py",
    "bench_precision_protocol.json",
    "bench_onnx.py",
    "test_bench.py",
    "halo.py",
    "halo_protocol.json",
    "halo_build.py",
    "halo_trial.py",
    "halo_score.py",
    "halo_bundle.py",
    "test_halo.py",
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
    "duet_protocol.json",
    "duet_review.json",
    "duet.py",
    "duet_ct.py",
    "ct_boxes.py",
    "duet_score.py",
    "duet_results.py",
    "duet_fixed.py",
    "duet_volume.py",
    "duet_gallery.py",
    "duet.html.in",
    "duet_panels.py",
    "soft.py",
    "verify_duet.py",
    "test_duet.py",
    "normals.py",
    "test_normals.py",
    "profile_protocol.json",
    "profile_probe.py",
    "depth_protocol.json",
    "depth_duet_protocol.json",
    "depth_rays.py",
    "depth_data.py",
    "depth_score.py",
    "depth_external.py",
    "depth_duet.py",
    "depth_bundle.py",
    "depth_figure.py",
    "verify_depth.py",
    "test_depth.py",
    "contrast_protocol.json",
    "contrast.py",
    "test_contrast.py",
    "split74.py",
    "matched_protocol.json",
    "matched_labels.py",
    "matched_ct.py",
    "matched_offline.py",
    "matched_stos.py",
    "matched_reader.py",
    "matched_score.py",
    "matched_panels.py",
    "matched_bundle.py",
    "test_matched.py",
    "test_matched_offline.py",
    "gap_protocol.json",
    "gap_sampling.py",
    "gap_data.py",
    "gap_reader.py",
    "gap_score.py",
    "gap_stos.py",
    "gap_panels.py",
    "gap_bundle.py",
    "test_gap.py",
    "blank_protocol.json",
    "blank_selection.py",
    "blank_score.py",
    "blank_panels.py",
    "blank_bundle.py",
    "test_blank.py",
    "native_packs.py",
    "test_native_packs.py",
    "rescue_protocol.json",
    "rescue_ct_protocol.json",
    "rescue_review_protocol.json",
    "rescue_replication_protocol.json",
    "rescue_sources.py",
    "rescue_data.py",
    "rescue_targets.py",
    "rescue_reference.py",
    "rescue_reader.py",
    "rescue_score.py",
    "rescue_test_data.py",
    "rescue_ct.py",
    "rescue_ct_score.py",
    "rescue_review.py",
    "rescue_v4.py",
    "rescue_panels.py",
    "rescue_bundle.py",
    "verify_rescue.py",
    "test_rescue.py",
]
READER_TRIAL = [
    "rescue_v3_protocol.json",
    "rescue_delta_protocol.json",
    "rescue_context.py",
    "rescue_v3.py",
    "rescue_v3_score.py",
    "rescue_delta.py",
    "rescue_delta_score.py",
    "test_rescue_v3.py",
    "reader_trial_bundle.py",
]


def source_file(path):
    """Map an allow-listed flat kit name to its file in the source checkout."""
    if path.parent != Path(".") or path.suffix not in {".py", ".json", ".in"}:
        return path
    if not Path(
        "src/release/bundle.py"
    ).is_file():  # Standalone archives already have flat names.
        return path
    if path.name.startswith("test_"):
        return Path("tests") / path
    (match,) = Path("src").glob(f"*/{path.name}")
    return match


def members(files):
    return [(source_file(path), path) for path in files]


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
                intro = src.read_text().partition("## Choose an artifact")[2]
                usage = (
                    "# OneSheet\n\n## Choose an artifact"
                    + intro.partition("## Evidence 1:")[0]
                )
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
    plan = json.loads(source_file(Path("v3_protocol.json")).read_text())
    names = [f"{a}-{s}.pt" for a in plan["arms"] for s in plan["seeds"]]
    names.extend(f"train-{s}.json" for s in plan["seeds"])
    files = [(home / "adapters" / n, Path("v3/adapters") / n) for n in names] + [
        (Path("LICENSE"), Path("v3/LICENSE")),
        (source_file(Path("v3_protocol.json")), Path("v3/v3_protocol.json")),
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
    plan = json.loads(source_file(Path("core_protocol.json")).read_text())
    names = [f"{a}-{s}.pt" for a in plan["arms"] for s in plan["seeds"]]
    names.extend(f"train-{s}.json" for s in plan["seeds"])
    models = [(home / "adapters" / n, Path("consensus/adapters") / n) for n in names]
    models.extend(
        [
            (Path("LICENSE"), Path("consensus/adapters/LICENSE")),
            (
                source_file(Path("core_protocol.json")),
                Path("consensus/adapters/core_protocol.json"),
            ),
            (home / "fresh/cases.json", Path("consensus/adapters/fresh.json")),
            (home / "fresh/SHA256SUMS", Path("consensus/adapters/fresh.sha256")),
        ]
    )
    archive(DIST / "onesheet-core-models.zip", models)


def duet_bundle():
    home = ROOT / "duet"
    pack = home / "pack"
    files = ["surfaces.json", "review-key.json"]
    for obj in ("0841", "1447"):
        files.extend(
            obj + ext for ext in (".parquet", "-queries.npz", "-scores.npz", "-ct.json")
        )
    (pack / "SHA256SUMS").write_text(
        "".join(f"{digest(pack / n)}  {n}\n" for n in sorted(files))
    )
    # This one download is executable from an empty directory. No CUDA,
    # pretrained weights, CT downloads, training data or Git checkout required.
    kit = [
        "LICENSE",
        "pyproject.toml",
        "uv.lock",
        "protocol.json",
        "duet_protocol.json",
        "duet_review.json",
        "blocks.py",
        "sources.py",
        "score.py",
        "duet.py",
        "duet_score.py",
        "verify_duet.py",
        "duet_volume.py",
        "ct_boxes.py",
        "results/duet.csv",
        "results/duet-review.csv",
        "results/duet-bootstrap.json",
        "results/duet.png",
        "results/duet-review.png",
        "results/duet-examples.json",
        "results/duet-fixed.csv",
        "results/duet-transfer.csv",
        "results/duet-transfer.png",
        "results/soft.json",
        "results/soft-labels.png",
        "results/soft-references.csv",
    ]
    readme = Path("README.md").read_text().split("## Native and Core", 1)[0]
    # Keep the Duet kit self-contained; later releases have separate downloads.
    intro = readme[
        readme.index("**Train:**") : readme.index("## Try six training crops")
    ]
    trial = readme[readme.index("## PHerc0009B matched trial") :]
    readme = readme.split("\n", 1)[0] + "\n\n" + intro + trial
    (home / "README.md").write_text(
        readme
        + "[Full evidence, provenance and rebuild instructions](https://github.com/praysimanjuntak/onesheet/tree/v0.4.0). See LICENSE for terms.\n"
    )
    include = [Path(p) for p in kit] + [pack / n for n in [*files, "SHA256SUMS"]]
    include.extend(home / f"{obj}-volume.json" for obj in ("0841", "1447"))
    archive(
        DIST / "onesheet-duet.zip",
        [(source_file(p), Path("onesheet") / p) for p in include]
        + [
            (home / n, Path("onesheet") / n)
            for n in ("onesheet-duet.html", "README.md")
        ],
    )
    shutil.copyfile(home / "onesheet-duet.html", DIST / "onesheet-duet.html")
    soft = home / "soft"
    with (soft / "weights.csv").open() as f:
        names = [r["sid"] + ".png" for r in csv.DictReader(f)]
    items = [
        soft / n
        for n in [
            *names,
            "points.parquet",
            "tiles.npz",
            "weights.csv",
            "stos.parquet",
            "train.json",
        ]
    ]
    items.extend(ROOT / "canvases" / n for n in [*names, "canvases.csv"])
    archive(
        DIST / "onesheet-soft.zip",
        [(p, p.relative_to(ROOT)) for p in items]
        + [(Path("LICENSE"), Path("duet/soft/LICENSE"))],
    )
    trial = home / "9b"
    instructions = (
        Path("README.md")
        .read_text()
        .split("## PHerc0009B matched trial", 1)[1]
        .split("\n## ", 1)[0]
    )
    (trial / "README.md").write_text("# PHerc0009B matched trial" + instructions)
    names = [
        "soft.json",
        "soft.parquet",
        "uniform.json",
        "uniform.parquet",
        "groups.csv",
        "README.md",
    ]
    archive(
        DIST / "onesheet-9b.zip",
        [(trial / n, Path("onesheet-9b") / n) for n in names]
        + [(Path("LICENSE"), Path("onesheet-9b/LICENSE"))],
    )
    plan = json.loads(source_file(Path("duet_protocol.json")).read_text())
    adapters = [f"{a}-{seed}.pt" for a in plan["arms"] for seed in plan["seeds"]]
    adapters.extend(f"train-{seed}.json" for seed in plan["seeds"])
    archive(
        DIST / "onesheet-duet-models.zip",
        [(home / "adapters" / n, Path("duet/adapters") / n) for n in adapters]
        + [
            (Path("LICENSE"), Path("duet/adapters/LICENSE")),
            (
                source_file(Path("duet_protocol.json")),
                Path("duet/adapters/duet_protocol.json"),
            ),
        ],
    )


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
    policy = json.loads(source_file(Path("protocol.json")).read_text())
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
    duet_bundle()
    results = [
        p for p in Path("results").iterdir() if p.suffix in (".json", ".csv", ".png")
    ]
    preview = [Path("rescue_gallery.py"), Path("rescue.html.in")]
    archive(
        DIST / "onesheet-code.zip",
        [
            (source_file(p), Path("onesheet") / p)
            for p in [*map(Path, CODE + READER_TRIAL), *preview, *results]
        ],
    )
    assets = [*DIST.glob("onesheet-*.zip"), DIST / "onesheet-duet.html"]
    sums = [f"{digest(p)}  {p.name}\n" for p in sorted(assets)]
    (DIST / "SHA256SUMS").write_text("".join(sums))


if __name__ == "__main__":
    main()
