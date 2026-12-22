"""Post-hoc runtime check on Mini's largest AP loss. No training or re-quantization."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from bench import ROOT, pixels, score
from bench_precision import PROTOCOL, verify

CHIP = "20260220213127.npy"
EXTRA = Path("results/bench-onnx-fp32.npy")


def recall_counts(truth, p):
    if not truth.any() or truth.all() or not np.isfinite(p).all():
        raise ValueError("expected both classes and finite scores")
    positive = p[truth]
    k = len(positive) - int(np.ceil(0.8 * len(positive)))
    threshold = np.partition(positive, k)[k]
    called = p >= threshold
    return {
        "threshold": float(threshold),
        "tp": int(called[truth].sum()),
        "fp": int(called[~truth].sum()),
        "ties": int((p == threshold).sum()),
    }


def export(plan):
    import onnxruntime as ort
    import torch

    verify(Path("lite_model.py"), plan["model_sha256"])
    from lite_model import Local3DStem2DUNet, normalize_stack_zscore, sigmoid

    spec = plan["checkpoints"]["ink_9um"]
    weights = Path("models") / Path(spec["url"]).name
    verify(weights, spec["sha256"])
    torch.set_num_threads(4)
    model = Local3DStem2DUNet().eval()
    model.load_state_dict(
        torch.load(weights, map_location="cpu", weights_only=True)["model"], strict=True
    )
    x = normalize_stack_zscore(np.load(ROOT / "ct" / CHIP))[None, None]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "fp32.onnx"
        torch.onnx.export(
            model,
            torch.from_numpy(x),
            path,
            opset_version=18,
            dynamo=False,
            input_names=["ct_slab"],
            output_names=["ink_logits"],
        )
        session = ort.InferenceSession(
            str(path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        pred = sigmoid(session.run(None, {"ct_slab": x})[0][0, 0])
        np.save(EXTRA, pred)


def main(generate):
    plan = json.loads(PROTOCOL.read_text())
    verify(ROOT / "cases.json", plan["cases_sha256"])
    case = next(
        c
        for c in json.loads((ROOT / "cases.json").read_text())
        if c["sid"] + ".npy" == CHIP
    )
    for folder, field in [("ct", "ct_sha256"), ("labels", "label_sha256")]:
        verify(ROOT / folder / CHIP, case[field])
    if generate:
        export(plan)
    label = np.load(ROOT / "labels" / CHIP)
    keep = label > 0
    y = label[keep]
    data = {
        "sid": case["sid"],
        "ink": case["ink"],
        "blank": case["n"] - case["ink"],
        "methods": {},
    }
    for name, path in [
        ("torch_fp32", ROOT / "ink_9um_fp32" / CHIP),
        ("onnx_fp32", EXTRA),
        ("onnx_int8", ROOT / "ink_9um" / CHIP),
    ]:
        p = np.load(path)
        data["methods"][name] = {
            "raw_at_80": recall_counts(y == 2, p[keep]),
            "uint16": score(y, pixels(p, keep)),
        }
    text = json.dumps(data, indent=2, allow_nan=False) + "\n"
    Path("results/bench-onnx.json").write_text(text)
    print(text)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--export", action="store_true")
    main(cli.parse_args().export)
