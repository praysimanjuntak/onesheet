"""Run a pinned single-chip suite using the same in-memory inputs on any host."""

import argparse
import hashlib
import io
import json
import platform
import sys
import tarfile
from pathlib import Path

import numpy as np
import onnxruntime as ort


def run(graph, inputs, no_opt=False):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    if no_opt:
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(
        graph, sess_options=opts, providers=["CPUExecutionProvider"]
    )
    key = sess.get_inputs()[0].name
    maps = []
    for x in inputs:
        logits = sess.run(None, {key: x})[0][0, 0]
        if not np.isfinite(logits).all():
            raise ValueError("non-finite logits")
        maps.append(1 / (1 + np.exp(-np.clip(logits, -40, 40))))
    return np.stack(maps)


def main(stream, out):
    pins = Path("results/portable-inputs.json").read_bytes()
    plan = json.loads(pins)
    expected = {"inputs.npz": plan["inputs"]}
    for name, graphs in plan["graphs"].items():
        for arm, sha in graphs.items():
            expected[f"{name}-{arm}.onnx"] = sha
    maps = {}
    with tarfile.open(fileobj=stream, mode="r|") as archive:
        for member in archive:
            if (
                not member.isfile()
                or member.name not in expected
                or member.size > 200_000_000
            ):
                raise ValueError("unexpected archive member: " + member.name)
            data = archive.extractfile(member).read()
            if hashlib.sha256(data).hexdigest() != expected.pop(member.name):
                raise ValueError("input hash mismatch: " + member.name)
            if member.name == "inputs.npz":
                with np.load(io.BytesIO(data)) as f:
                    ids = f.files
                    values = list(f.values())
            else:
                if "inputs.npz" in expected:
                    raise ValueError("put inputs.npz first")
                key = Path(member.name).stem
                maps[key] = run(data, values)
                if key == "ink_9um-static":
                    maps["ink_9um-no_opt"] = run(data, values, True)
                print(key, flush=True, file=sys.stderr)
            del data
    if expected:
        raise ValueError("missing inputs: " + str(list(expected)))
    np.savez_compressed(
        out,
        ids=ids,
        manifest=hashlib.sha256(pins).hexdigest(),
        arch=platform.machine(),
        ort=ort.__version__,
        numpy=np.__version__,
        **maps,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path, nargs="?")
    args = cli.parse_args()
    main(sys.stdin.buffer, args.output or sys.stdout.buffer)
