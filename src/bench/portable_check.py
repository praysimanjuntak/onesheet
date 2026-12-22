"""Run just the published ink_9um stress chip on this CPU. No PyTorch, no telemetry."""

import hashlib
import json
import platform
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort

from bench_onnx import recall_counts
from bench_precision import verify
from portable_run import run
from portable_trace import SID


def main():
    manifest = json.loads(Path("results/portable-inputs.json").read_text())
    source = json.loads(Path("results/portable-trace.json").read_text())["runs"][
        "x86_64"
    ]
    root = Path("data/probe")
    x = np.load(root / "chip.npy")
    if hashlib.sha256(x).hexdigest() != source["input_sha256"]:
        raise ValueError("wrong normalized CT")
    label = root / (SID + ".npy")
    case = next(
        r
        for r in json.loads(Path("results/bench-mini.json").read_text())
        if r["sid"] == SID
    )
    verify(label, case["label_sha256"])
    truth = np.load(label)
    report = {
        "arch": platform.machine(),
        "ort": ort.__version__,
        "numpy": np.__version__,
        "input_sha256": source["input_sha256"],
        "sid": SID,
        "methods": {},
    }
    for method, filename, protocol in [
        ("static", "ink_9um_int8_qdq.onnx", "bench_protocol.json"),
        ("dynconv", "ink-9um-int8.onnx", "field_protocol.json"),
    ]:
        path = Path("models") / filename
        if path.is_file():
            graph = path.read_bytes()
        else:
            rev = json.loads(Path(__file__).with_name(protocol).read_text())["revision"]
            url = f"https://huggingface.co/archie-fox/vesuvius-lite-onnx/resolve/{rev}/{filename}"
            with urlopen(url, timeout=90) as res:
                graph = res.read(50_000_000)
        sha = hashlib.sha256(graph).hexdigest()
        if sha != manifest["graphs"]["ink_9um"][method]:
            raise ValueError("graph checksum mismatch: " + method)
        for disabled in [False, True] if method == "static" else [False]:
            m = "static_no_opt" if disabled else method
            pred = run(graph, [x], disabled)[0]
            report["methods"][m] = {
                "graph_sha256": sha,
                **recall_counts(truth == 2, pred),
            }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
