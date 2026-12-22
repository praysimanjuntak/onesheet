"""Replay the identical-byte host comparison, including threshold transfer."""

import hashlib
import json
from pathlib import Path

import numpy as np

from bench_precision import differences, verify
from field import RESULTS
from field_score import compare, save

ROOT = Path("data/probe")


def checked(path, arch, manifest):
    with np.load(path, allow_pickle=False) as d:
        if (
            d["manifest"].item() != manifest
            or d["arch"].item() != arch
            or d["ort"].item() != "1.32.0"
        ):
            raise ValueError("wrong architecture, ONNX runtime, graph or input bytes")
        return dict(d)


def main():
    spec = json.loads(Path(__file__).with_name("portability_protocol.json").read_text())
    pins = (RESULTS / "portable-inputs.json").read_bytes()
    graphs = json.loads(pins)["graphs"]
    hosts = spec["hosts"]
    data = {
        h: checked(ROOT / (h + ".npz"), h, hashlib.sha256(pins).hexdigest())
        for h in hosts
    }
    cases = json.loads((RESULTS / "bench-mini.json").read_text())
    for d in data.values():
        if d["ids"].tolist() != [c["sid"] for c in cases]:
            raise ValueError("mismatched chip order")
    rows, drift = [], []
    for i, c in enumerate(cases):
        sid = c["sid"]
        path = ROOT / (sid + ".npy")
        verify(path, c["label_sha256"])
        labels = np.load(path)
        keep = labels > 0
        truth = labels[keep]
        for name, methods in graphs.items():
            arms = list(methods)
            if name == "ink_9um":
                arms.append("no_opt")
            for host in hosts:
                probs = [data[host][name + "-" + arm][i][keep] for arm in arms]
                for r in compare(truth, probs, arms):
                    rows.append(
                        {
                            "reader": name,
                            "arch": host,
                            "sid": sid,
                            "scroll": c["scroll"],
                            "support": c["n"],
                            "ink": c["ink"],
                            **r,
                        }
                    )
            for arm in arms:
                a, b = [data[h][name + "-" + arm][i] for h in hosts]
                drift.append(
                    {
                        "reader": name,
                        "method": arm,
                        "sid": sid,
                        **differences(a, b, keep),
                        "max_abs": float(np.abs(a[keep] - b[keep]).max()),
                    }
                )
    means = {}
    for arm in ("fp32", "static", "dynconv", "safe", "no_opt"):
        across = [r for r in drift if r["method"] == arm]
        means[arm] = {
            "maps": len(across),
            "mean_mae": float(np.mean([x["mae"] for x in across])),
            "worst_mae": max(across, key=lambda r: r["mae"]),
        }
    focus = [
        r for r in rows if r["sid"] == "20260220213127" and r["reader"] == "ink_9um"
    ]
    out = {
        "hosts": {
            k: {"ort": d["ort"].item(), "numpy": d["numpy"].item()}
            for k, d in data.items()
        },
        "stress_case": focus,
        "across_hosts": means,
        "per_pair": drift,
    }
    save("portable", rows, out)
    for r in focus:
        print(
            r["arch"],
            r["method"],
            r["ap"],
            r["tp"],
            r["fp"],
            r["fp_delta"],
            r["fixed_tp_delta"],
            r["fixed_fp_delta"],
        )
    print(means)


if __name__ == "__main__":
    main()
