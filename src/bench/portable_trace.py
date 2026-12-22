"""Post-hoc ink_9um stress probe. Stream raw QDQ cut points, not model weights, across hosts."""

import argparse
import hashlib
import io
import json
import platform
import sys
import tarfile
from pathlib import Path

import numpy as np

from bench_onnx import recall_counts
from bench_precision import verify

ROOT = Path("data/probe")
PINS = Path("results/portable-inputs.json")
SID = "20260220213127"


def graph():
    import onnx

    source = ROOT / "ink_9um-static.onnx"
    verify(source, json.loads(PINS.read_text())["graphs"]["ink_9um"]["static"])
    net = onnx.load(source)
    for node in net.graph.node:
        if node.op_type == "QuantizeLinear":
            entry = net.graph.output.add()
            entry.name = node.output[0]
    onnx.save(net, ROOT / "trace.onnx")


def run():
    import onnxruntime as ort

    pins = json.loads(PINS.read_text())
    expected = {
        "inputs.npz": pins["inputs"],
        "ink_9um-static.onnx": pins["graphs"]["ink_9um"]["static"],
    }
    output = {}
    info = {
        "arch": platform.machine(),
        "ort": ort.__version__,
        "sid": SID,
        "threads": 2,
        "graphs": {},
    }
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as arc:
        for f in arc:
            if (
                not f.isfile()
                or f.size > 100_000_000
                or f.name not in (*expected, "trace.onnx")
            ):
                raise ValueError("unexpected input: " + f.name)
            data = arc.extractfile(f).read()
            sha = hashlib.sha256(data).hexdigest()
            if f.name in expected and sha != expected.pop(f.name):
                raise ValueError("changed input: " + f.name)
            if f.name == "inputs.npz":
                with np.load(io.BytesIO(data)) as z:
                    x = z[SID]
                info["input_sha256"] = hashlib.sha256(x).hexdigest()
                continue
            info["graphs"][f.name] = sha
            for mode in (
                ["trace"]
                if f.name == "trace.onnx"
                else ["ORT_ENABLE_ALL", "ORT_DISABLE_ALL"]
            ):
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 2
                opts.inter_op_num_threads = 1
                opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
                opts.graph_optimization_level = getattr(
                    ort.GraphOptimizationLevel,
                    mode if mode != "trace" else "ORT_DISABLE_ALL",
                )
                sess = ort.InferenceSession(
                    data, sess_options=opts, providers=["CPUExecutionProvider"]
                )
                info["providers"] = sess.get_providers()
                pred, *states = sess.run(None, {sess.get_inputs()[0].name: x})
                output[mode] = pred[0, 0]
                if mode == "trace":
                    info["cuts"] = [v.name for v in sess.get_outputs()[1:]]
                    output.update({str(i): a for i, a in enumerate(states)})
                del sess
    if expected or not info.get("cuts"):
        raise ValueError("incomplete trace inputs")
    np.savez(sys.stdout.buffer, info=json.dumps(info), **output)


def compare():
    truth = np.load(ROOT / (SID + ".npy"))
    reports = {}
    identity = None
    with (
        np.load(ROOT / "trace-x86_64.npz") as pc,
        np.load(ROOT / "trace-arm64.npz") as mac,
    ):
        for arch, data in [("x86_64", pc), ("arm64", mac)]:
            meta = json.loads(data["info"].item())
            if (
                arch != meta["arch"]
                or meta["providers"] != ["CPUExecutionProvider"]
                or meta["ort"] != "1.32.0"
            ):
                raise ValueError("inconsistent runtime")
            names = meta.pop("cuts")
            current = names, meta["input_sha256"], meta["graphs"]
            if identity is not None and identity != current:
                raise ValueError("different inputs")
            identity = current
            np.testing.assert_array_equal(data["trace"], data["ORT_DISABLE_ALL"])
            for mode in ["ORT_ENABLE_ALL", "ORT_DISABLE_ALL"]:
                logits = data[mode]
                meta[mode] = {
                    "raw_logits_sha256": hashlib.sha256(logits).hexdigest(),
                    **recall_counts(truth[truth > 0] == 2, logits[truth > 0]),
                }
            reports[arch] = meta
        trace = []
        for i, name in enumerate(names):
            a, b = pc[str(i)], mac[str(i)]
            if a.shape != b.shape or a.dtype != b.dtype:
                raise ValueError("different graph cut shape or type")
            trace.append(
                {
                    "index": i,
                    "output": name,
                    "count": a.size,
                    "different": int(np.count_nonzero(a != b)),
                    "largest_code_gap": int(np.abs(a.astype("i2") - b).max()),
                }
            )
    Path("results/portable-trace.json").write_text(
        json.dumps({"runs": reports, "cuts": trace}, indent=2) + "\n"
    )
    print(
        reports,
        len(trace),
        "activation checks",
        next((x for x in trace if x["different"]), None),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["graph", "run", "compare"])
    {"graph": graph, "run": run, "compare": compare}[cli.parse_args().action]()
