"""Post hoc: isolate the four differing codes at the first static quantizer on the stress chip."""

import argparse
import hashlib
import io
import json
import platform
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from bench_onnx import recall_counts
from bench_precision import verify
from portable_trace import ROOT, SID

REPORT = Path("results/portable-trace.json")


def tail(net, cut, sample):
    """Keep exactly the ancestors of the output downstream of the specified input."""
    import onnx

    required = {net.graph.output[0].name}
    suffix = []
    for node in reversed(net.graph.node):
        if cut not in node.output and required.intersection(node.output):
            required.update(node.input)
            suffix.append(node)
    if cut not in required or net.graph.input[0].name in required:
        raise ValueError("not a complete graph separator")
    del net.graph.node[:]
    net.graph.node.extend(reversed(suffix))
    params = [v for v in net.graph.initializer if v.name in required]
    del net.graph.initializer[:]
    net.graph.initializer.extend(params)
    net.graph.input[0].CopyFrom(
        onnx.helper.make_tensor_value_info(
            cut, onnx.helper.np_dtype_to_tensor_dtype(sample.dtype), sample.shape
        )
    )
    onnx.checker.check_model(net)
    return net.SerializeToString()


def prepare():
    import onnx

    runs = json.loads(REPORT.read_text())["runs"]
    path = ROOT / "ink_9um-static.onnx"
    verify(path, runs["arm64"]["graphs"][path.name])
    net = onnx.load(path)
    cut = next(n.output[0] for n in net.graph.node if n.op_type == "QuantizeLinear")
    inputs = []
    for arch in ("x86_64", "arm64"):
        with np.load(ROOT / f"trace-{arch}.npz") as data:
            if json.loads(data["info"].item())["cuts"][0] != cut:
                raise ValueError("wrong code array")
            inputs.append(data["0"])
    a, b = inputs
    if a.dtype != np.uint8 or b.dtype != a.dtype or np.count_nonzero(a != b) != 4:
        raise ValueError("this diagnostic requires the published four-code fixture")
    np.savez_compressed(ROOT / "codes.npz", intel=a, apple=b)
    with ZipFile(ROOT / "swap.zip", "w") as z:
        z.writestr(ZipInfo("suffix.onnx"), tail(net, cut, a))
        z.writestr(ZipInfo("intel.bin"), a.tobytes(), compress_type=ZIP_DEFLATED)
        z.writestr(ZipInfo("apple.bin"), b.tobytes(), compress_type=ZIP_DEFLATED)


def inject(graph, a, b):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(
        graph, sess_options=opts, providers=["CPUExecutionProvider"]
    )
    diff = np.flatnonzero(a != b)
    if len(diff) != 4:
        raise ValueError("expected four changes")
    outputs = []
    for mask in range(16):
        x = a.copy()
        for i, pos in enumerate(diff):
            if mask & (1 << i):
                x.flat[pos] = b.flat[pos]
        outputs.append(sess.run(None, {sess.get_inputs()[0].name: x})[0][0, 0])
    return outputs


def local(path):
    import onnx

    info = json.loads(REPORT.read_text())
    verify(path, info["runs"]["x86_64"]["graphs"]["ink_9um-static.onnx"])
    with np.load(ROOT / "codes.npz") as codes:
        a, b = codes["intel"], codes["apple"]
    graph = tail(onnx.load(path), info["cuts"][0]["output"], a)
    label = np.load(ROOT / (SID + ".npy"))
    for mask, logits in enumerate(inject(graph, a, b)):
        print(mask, recall_counts(label == 2, logits))


def run(expected):
    buf = sys.stdin.buffer.read(50_000_000)
    sha = hashlib.sha256(buf).hexdigest()
    if sha != expected:
        raise ValueError("changed probe")
    with ZipFile(io.BytesIO(buf)) as z:
        a, b = [
            np.frombuffer(z.read(n + ".bin"), dtype="u1").reshape(1, 32, 256, 256)
            for n in ("intel", "apple")
        ]
        outputs = inject(z.read("suffix.onnx"), a, b)
    np.savez(
        sys.stdout.buffer,
        arch=platform.machine(),
        fixture=sha,
        logits=outputs,
        indices=np.argwhere(a != b),
        intel=a[a != b],
        apple=b[a != b],
    )


def score():
    label = np.load(ROOT / (SID + ".npy"))
    y = label[label > 0] == 2
    with np.load(ROOT / "swap-x86_64.npz") as source:
        sha = source["fixture"].item()
    runs = json.loads(REPORT.read_text())["runs"]
    result = {"fixture": sha, "runs": {}}
    for arch, mask in [("x86_64", 0), ("arm64", 15)]:
        with np.load(ROOT / f"swap-{arch}.npz") as d:
            if d["arch"].item() != arch or d["fixture"].item() != sha:
                raise ValueError("wrong replay host or fixture")
            logits = d["logits"]
            if (
                hashlib.sha256(logits[mask]).hexdigest()
                != runs[arch]["ORT_DISABLE_ALL"]["raw_logits_sha256"]
            ):
                raise ValueError("suffix did not reproduce unmodified graph logits")
            for k in ("indices", "intel", "apple"):
                result[k] = d[k].tolist()
            rows = [recall_counts(y, m[label > 0]) for m in logits]
            result["runs"][arch] = rows
            print(arch, [r["fp"] for r in rows])
            if arch == "x86_64":
                intel = logits
            else:
                result["cross_host_max_logit_difference"] = (
                    np.abs(intel - logits).max(axis=(1, 2)).tolist()
                )
    Path("results/portable-swap.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["prepare", "run", "score", "local"])
    cli.add_argument("--model", type=Path, default=Path("models/ink_9um_int8_qdq.onnx"))
    cli.add_argument("--sha")
    args = cli.parse_args()
    if args.action == "run":
        run(args.sha)
    elif args.action == "prepare":
        prepare()
    elif args.action == "local":
        local(args.model)
    else:
        score()
