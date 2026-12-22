"""Post-hoc four-site controls for the same archived ink_9um diagnostic chip."""

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from bench_onnx import recall_counts
from bench_precision import verify
from portable_swap import REPORT, tail
from portable_trace import PINS, ROOT, SID

CUT = "/depth_fusion/Concat_output_0"


def session(graph):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    s = ort.InferenceSession(
        graph, sess_options=opts, providers=["CPUExecutionProvider"]
    )
    key = s.get_inputs()[0].name
    return lambda x: s.run(None, {key: x})


def main():
    manifest = json.loads(PINS.read_text())
    verify(ROOT / "inputs.npz", manifest["inputs"])
    with np.load(ROOT / "inputs.npz") as d:
        x = d[SID]
    y = np.load(ROOT / (SID + ".npy"))
    if not y.all():
        raise ValueError("the stress chip should be fully labeled")
    truth = y == 2
    arch = platform.machine()
    observed = json.loads(REPORT.read_text())["runs"][arch]["ORT_DISABLE_ALL"]
    with (
        np.load(ROOT / "trace-x86_64.npz") as a,
        np.load(ROOT / "trace-arm64.npz") as b,
    ):
        start, end = a["0"], b["0"]
    flips = np.flatnonzero(start != end)
    signs = end.ravel()[flips].astype("i2") - start.ravel()[flips]
    if len(flips) != 4 or not (np.abs(signs) == 1).all():
        raise ValueError("different cut fixture")
    rng = np.random.default_rng(221227)
    positions = {"observed": [flips], "same_channels": [], "global": []}
    for _ in range(32):
        positions["same_channels"].append(
            flips // 65536 * 65536 + rng.integers(65536, size=4)
        )
        positions["global"].append(rng.choice(start.size, 4, replace=False))
    result = {"arch": arch, "seed": 221227, "signs": signs.tolist(), "runs": {}}
    for method in ("static", "static_prequant", "fp32", "dynconv"):
        graph = "static" if method == "static_prequant" else method
        src = ROOT / f"ink_9um-{graph}.onnx"
        verify(src, manifest["graphs"]["ink_9um"][graph])
        net = onnx.load(src)
        inf = net.graph.output.add()
        inf.CopyFrom(
            onnx.helper.make_tensor_value_info(CUT, onnx.TensorProto.FLOAT, start.shape)
        )
        full, fused = session(net.SerializeToString())(x)
        del net.graph.output[-1]
        if method == "static":
            if hashlib.sha256(full[0, 0]).hexdigest() != observed["raw_logits_sha256"]:
                raise ValueError("exposing stem changed logits")
            init = {v.name: v for v in net.graph.initializer}
            scale = onnx.numpy_helper.to_array(init[CUT + "_scale"]).item()
            result["step"] = scale
            ref = fused
            cut = CUT + "_QuantizeLinear_Output"
            fused = start if arch == "x86_64" else end
            step = signs if arch == "x86_64" else -signs
        else:
            np.testing.assert_array_equal(fused, ref)
            cut = CUT
            step = (signs if arch == "x86_64" else -signs) * scale
        fn = session(tail(net, cut, fused))
        np.testing.assert_array_equal(fn(fused)[0], full)
        base = recall_counts(truth, full[0, 0])
        report = {"baseline": base}
        new = fused.copy()
        for group, draws in positions.items():
            rows = []
            for ids in draws:
                values = fused.flat[ids] + step
                if method == "static" and (values.min() < 0 or values.max() > 255):
                    raise ValueError("out-of-range code in noise fixture")
                new.flat[ids] = values
                logits = fn(new)[0][0, 0]
                new.flat[ids] = fused.flat[ids]
                counts = recall_counts(truth, logits)
                rows.append(
                    {
                        "index": ids.tolist(),
                        "fp": counts["fp"],
                        "tp": counts["tp"],
                        "delta": counts["fp"] - base["fp"],
                    }
                )
            report[group] = rows
            changes = np.abs([r["delta"] for r in rows])
            print(
                method,
                group,
                "median and max |delta FP|",
                np.median(changes),
                changes.max(),
                flush=True,
            )
        result["runs"][method] = report
    if arch == "x86_64" and result["runs"]["static"]["observed"][0]["fp"] != 12113:
        raise ValueError("failed to reproduce the four-code intervention")
    Path("results/portable-noise.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
