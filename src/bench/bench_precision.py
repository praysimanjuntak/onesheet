"""Compare Mini FP32 scores with the published INT8 scores. NumPy only for replay."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from bench import ROOT, evaluate

PROTOCOL = Path(__file__).with_name("bench_precision_protocol.json")


def verify(path, sha):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError("unexpected input: " + str(path))


def infer(plan, cases):
    import torch

    verify(Path("lite_model.py"), plan["model_sha256"])
    from lite_model import Local3DStem2DUNet, normalize_stack_zscore, sigmoid

    torch.set_num_threads(4)
    exports = json.loads(Path(__file__).with_name("bench_protocol.json").read_text())[
        "models"
    ]
    model = Local3DStem2DUNet().eval()
    inputs = {}
    for c in cases:
        p = ROOT / "ct" / (c["sid"] + ".npy")
        verify(p, c["ct_sha256"])
        inputs[p.name] = torch.from_numpy(normalize_stack_zscore(np.load(p)))[
            None, None
        ]
    for name, spec in plan["checkpoints"].items():
        path = Path("models") / Path(spec["url"]).name
        verify(path, spec["sha256"])
        state = torch.load(path, map_location="cpu", weights_only=True)["model"]
        model.load_state_dict(state, strict=True)
        # The export keeps the complete 3D stem in float. Distinguishes two identically named ink_9um releases.
        onnx = Path("models") / (name + "_int8_qdq.onnx")
        verify(onnx, exports[name])
        raw = onnx.read_bytes()
        for part in ("features.0", "features.3", "attention_logits"):
            if state[f"depth_fusion.{part}.weight"].numpy().tobytes() not in raw:
                raise ValueError("3D stem is not the exported checkpoint: " + name)
        del raw, state
        folder = ROOT / (name + "_fp32")
        folder.mkdir(exist_ok=True)
        with torch.inference_mode():
            for file, x in inputs.items():
                logits = model(x)[0, 0].numpy()
                if not np.isfinite(logits).all():
                    raise ValueError("nonfinite output: " + name)
                np.save(folder / file, sigmoid(logits))
        print(name, "verified stem and predicted all eight chips", flush=True)
    Path("results/bench-fp32-runtime.json").write_text(
        json.dumps(
            {"torch": str(torch.__version__), "numpy": np.__version__, "device": "cpu"},
            indent=2,
        )
        + "\n"
    )


def differences(a, b, keep):
    x, y = a[keep].astype("f8"), b[keep].astype("f8")
    return {
        "pearson": float(np.corrcoef(x, y)[0, 1]) if np.ptp(x) and np.ptp(y) else None,
        "mae": float(np.abs(y - x).mean()),
    }


def compare(name, cases):
    fp = name + "_fp32"
    left, right = evaluate(ROOT / fp), evaluate(ROOT / name)
    prior = json.loads(Path("results/bench-lite.json").read_text())["models"][name]
    if right != prior:
        raise ValueError("the released Mini control did not replay: " + name)

    def pair(a, b):
        keys = ("ap", "auc", "fpr")
        return {
            "fp32": {k: a[k] for k in keys},
            "int8": {k: b[k] for k in keys},
            "delta": {k: b[k] - a[k] for k in keys},
        }

    rows = []
    for c, a, b in zip(cases, left["views"], right["views"], strict=True):
        p = c["sid"] + ".npy"
        keep = np.load(ROOT / "labels" / p) > 0
        diff = differences(np.load(ROOT / fp / p), np.load(ROOT / name / p), keep)
        rows.append(
            {
                "sid": c["sid"],
                "scroll": c["scroll"],
                "support": a["support"],
                **pair(a, b),
                **diff,
            }
        )
    objects = {
        k: pair(v[fp], right["per_object"][k][name])
        for k, v in left["per_object"].items()
    }
    equal = pair(left["equal_object"][fp], right["equal_object"][name])
    return {"equal_object": equal, "per_object": objects, "views": rows}


def main(run):
    plan = json.loads(PROTOCOL.read_text())
    path = ROOT / "cases.json"
    verify(path, plan["cases_sha256"])
    cases = json.loads(path.read_text())
    if run:
        infer(plan, cases)
    result = {name: compare(name, cases) for name in plan["checkpoints"]}
    for name, r in result.items():
        worst = min(r["views"], key=lambda v: v["delta"]["ap"])
        print(
            name,
            r["equal_object"],
            "min chip AP delta",
            worst["sid"],
            worst["delta"]["ap"],
        )
    Path("results/bench-precision.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--infer",
        action="store_true",
        help="Regenerate FP32 maps using the pinned local models",
    )
    main(cli.parse_args().infer)
