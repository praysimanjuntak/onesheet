"""Explicit public benchmark archive allowlists. No ONNX files or upstream checkpoints."""

import argparse
from pathlib import Path

from bench import ROOT
from bundle import DIST
from field import HOME, PLAN, RESULTS, cases
from portable_trace import ROOT as PROBE
from portable_trace import SID
from rescue_bundle import build
from shift import HOME as SHIFT
from shift import PLAN as ADAPT


def pack(edition):
    sids = [c["sid"] for c, _ in cases()]
    shared = [
        "LICENSE",
        "bench.py",
        "bench_onnx.py",
        "bench_precision.py",
        "bench_protocol.json",
        "bench_precision_protocol.json",
        "field_protocol.json",
        "results/bench-mini.json",
    ]
    scorer = ["field.py", "field_score.py", "results/bench-cases.json"]
    labels = [ROOT / "labels" / (s + ".npy") for s in sids]
    probe = [
        "portable_check.py",
        "portable_run.py",
        "portable_trace.py",
        "results/portable-inputs.json",
        "results/portable-trace.json",
        PROBE / "chip.npy",
    ]
    files = []
    staged = []
    if edition == "chip":
        headings = ["Reproduce one CPU chip"]
        files = shared + probe + [PROBE / (SID + ".npy"), "results/portable.png"]
    elif edition == "portable":
        headings = ["Reproduce one CPU chip", "Cross-host replay"]
        files = (
            shared
            + scorer
            + probe
            + [
                "portable_score.py",
                "portable_swap.py",
                PROBE / "codes.npz",
                "portability_protocol.json",
                "results/portable.png",
                "results/portable.csv",
                "results/portable.json",
                "results/portable-noise.json",
                "results/portable-swap.json",
            ]
        )
        files.extend(PROBE / (s + ".npy") for s in sids)
        files.extend(
            PROBE / (prefix + h + ".npz")
            for h in ("x86_64", "arm64")
            for prefix in ("", "swap-")
        )
    elif edition == "shift":
        headings = ["Shift training and evaluation"]
        files = (
            shared
            + scorer
            + labels
            + [
                "shift.py",
                "shift_score.py",
                "shift_protocol.json",
                "results/shift-fit.json",
                "results/shift.json",
                "results/shift.csv",
                SHIFT / "heads.npz",
            ]
        )
        files.extend(SHIFT / f"moments-{seed}.npz" for seed in ADAPT["seeds"])
        files.extend(SHIFT / "scores" / (s + ".npz") for s in sids)
    elif edition == "reader":
        headings = ["Run Fusion on CT"]
        demo = "ec_11_994172024_19_22"
        for name in PLAN["dynconv"]:
            if name in ("argus_v3", "reader_v3"):
                source = (
                    ROOT
                    / ("argus" if name == "argus_v3" else "stock")
                    / (demo + ".npy")
                )
            else:
                source = Path("data/native-fusion") / f"{demo}-{name}.npy"
            staged.append((source, Path("native") / (name + ".npy")))
        files = shared + [
            "field.py",
            "field_infer.py",
            "fusion.py",
            "fusion_reader.py",
            "fusion_protocol.json",
            "sources.py",
            "results/fusion-weights.json",
            "results/bench-cases.json",
            ROOT / "ct" / (demo + ".npy"),
        ]
    elif edition == "fusion":
        headings = ["Fusion training data"]
        files = [
            "LICENSE",
            "fusion_protocol.json",
            "fusion.py",
            "field_protocol.json",
            "results/fusion-weights.json",
            "results/halo-data.json",
            "results/rescue-manifest.json",
            "data/fusion/train.npz",
            "data/fusion/moments.npz",
        ]
    elif edition == "rectina":
        headings = [
            "Rectina score tables",
            "Reader placement control",
            "Rebuild the CPU comparison",
        ]
        files = (
            shared
            + scorer
            + [
                "pyproject.toml",
                "uv.lock",
                "sources.py",
                "field_infer.py",
                "rectina_protocol.json",
                "placement_protocol.json",
                "rectina.py",
                "rectina_counts.py",
                "rectina_reader.py",
                "robust_mad.py",
                "lite_tile.py",
                "placement.py",
                "test_field.py",
                "test_rectina_counts.py",
                "test_robust_mad.py",
                "test_placement.py",
                "results/rectina.json",
                "results/rectina.csv",
                "results/rectina-counts.npz",
                "results/rectina-budgets.json",
                "results/rectina-budgets.csv",
                "results/placement-reader_v3.npz",
                "results/placement-m6.npz",
                "results/placement-overlap.json",
                "results/rectina.png",
                "results/lite-tile.json",
                "results/placement.json",
                "results/placement.csv",
                "results/placement-reader_v3.json",
                "results/placement-m6.json",
            ]
        )
        files.extend(RESULTS / f"rectina-{m}.json" for m in ("m4", "m5", "m6"))
    elif edition == "field":
        headings = ["Field full-window replay", "Fusion transfer"]
        files = (
            shared
            + scorer
            + labels
            + [
                "results/field.json",
                "results/field.csv",
                "results/field.png",
                "results/field-worst.png",
                "results/field-examples.json",
                "fusion.py",
                "fusion_score.py",
                "fusion_protocol.json",
                "results/fusion-weights.json",
                "results/fusion.csv",
                "results/fusion.json",
                "results/fusion.png",
                "results/fusion-native.png",
                "fusion_native_protocol.json",
                "results/fusion-native.json",
                "results/fusion-native.csv",
            ]
        )
        files.extend(Path("data/native-fusion") / (s + ".npz") for s in sids)
        for model in PLAN["dynconv"]:
            files.append(RESULTS / f"field-{model}.json")
            files.extend(HOME / model / (s + ".npy") for s in sids)
    build("onesheet-" + edition, headings, [Path(p) for p in files], staged)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "kit",
        choices=["chip", "portable", "field", "shift", "fusion", "reader", "rectina"],
    )
    DIST.mkdir(exist_ok=True, parents=True)
    pack(cli.parse_args().kit)
