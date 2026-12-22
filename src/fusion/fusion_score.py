"""Compare frozen DynConv mixtures on all supervised Field positions."""

import argparse
import json
from pathlib import Path

import numpy as np

from bench import ROOT, score, summarize
from bench_onnx import recall_counts
from bench_precision import verify
from field import METHODS, cases, reference
from field_score import save, scores
from fusion import READERS, WEIGHTS, mix


def decide(rows, views, models):
    summary = summarize(rows, views, models)
    e = summary["equal_object"]
    failures = []
    for ctrl in models:
        if ctrl == "dual":
            continue
        if e["dual"]["ap"] <= e[ctrl]["ap"]:
            failures.append(f"AP did not exceed {ctrl}")
        if e["dual"]["fpr"] > e[ctrl]["fpr"] + 0.005:
            failures.append(f"FPR over 0.5 pp higher than {ctrl}")
    group = summary["per_object"]
    if sum(r["dual"]["ap"] > r["mean5"]["ap"] for r in group.values()) < 3:
        failures.append("fewer than three gains over mean5")
    for obj, r in group.items():
        if r["dual"]["ap"] < r["argus_v3"]["ap"] - 0.01:
            failures.append(obj + ": AP more than 0.01 below Argus V3")
    return {**summary, "recommend": not failures, "failures": failures}


NATIVE = Path("data/native-fusion")


def native_scores(c, keep, collect):
    sid = c["sid"]
    path = NATIVE / (sid + ".npz")
    if collect:
        arrays = []
        for k in READERS:
            if k in ("argus_v3", "reader_v3"):
                base = "argus" if k == "argus_v3" else "stock"
                src = ROOT / base / (sid + ".npy")
                verify(src, c[base + "_sha256"])
            else:
                src = NATIVE / f"{sid}-{k}.npy"
            a = np.load(src, mmap_mode="r")
            if a.dtype != np.uint16 or a.shape != keep.shape:
                raise ValueError("different native grid or encoding")
            arrays.append(a[keep])
        np.savez_compressed(path, readers=READERS, scores=np.stack(arrays))
    with np.load(path) as z:
        if z["readers"].tolist() != READERS:
            raise ValueError("unexpected native reader order")
        return z["scores"].astype("f4") / 65535


def main(native, collect):
    if native:
        plan = json.loads(
            Path(__file__).with_name("fusion_native_protocol.json").read_text()
        )
        verify(WEIGHTS, plan["weights"])
        verify(Path("results/bench-cases.json"), plan["cases"])
    weights = json.loads(WEIGHTS.read_text())
    if weights["readers"] != READERS:
        raise ValueError("unexpected reader order")
    combinations = {
        "mean5": [0.2] * 5,
        "mean2": [0.5, 0.5, 0, 0, 0],
        "single": weights["single"],
        "dual": weights["dual"],
    }
    rows = []
    views = {}
    for c, _ in cases():
        sid = c["sid"]
        views[sid] = c["scroll"]
        label = reference(c)
        keep = label > 0
        truth = label[keep]
        planes = (
            native_scores(c, keep, collect)
            if native
            else [scores(k, sid, len(truth))[METHODS.index("dynconv")] for k in READERS]
        )
        for name in [*READERS, *combinations]:
            if name in READERS:
                prob = planes[READERS.index(name)]
            else:
                prob = mix(planes, combinations[name])
            values = np.rint(prob.astype("f8") * 65535).astype("u2")
            rows.append(
                {
                    "sid": sid,
                    "scroll": c["scroll"],
                    "model": name,
                    "support": len(truth),
                    "ink": c["ink"],
                    **score(truth, values),
                    **recall_counts(truth == 2, prob),
                }
            )
    report = decide(rows, views, [*READERS, *combinations])
    save("fusion-native" if native else "fusion", rows, report)
    print(report["equal_object"], report["failures"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--native", action="store_true", help="score the supplemental 384px controls"
    )
    cli.add_argument(
        "--collect",
        action="store_true",
        help="assemble the 384px replay from original maps",
    )
    args = cli.parse_args()
    main(args.native or args.collect, args.collect)
