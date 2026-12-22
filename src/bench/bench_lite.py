"""Reproduce the Mini runs with the five pinned vesuvius-lite exports, on CPU only."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort

from bench import ROOT, evaluate


def main():
    plan = json.loads(Path(__file__).with_name("bench_protocol.json").read_text())
    url = (
        "https://huggingface.co/archie-fox/vesuvius-lite-onnx/resolve/"
        + plan["revision"]
        + "/"
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    cases = json.loads((ROOT / "cases.json").read_text())
    inputs = {}
    for c in cases:
        path = ROOT / "ct" / (c["sid"] + ".npy")
        with path.open("rb") as f:
            if (
                c["shape"] != [256, 256]
                or hashlib.file_digest(f, "sha256").hexdigest() != c["ct_sha256"]
            ):
                raise ValueError("expected the eight Mini chips, not full CT windows")
        ct = np.load(path).astype("f4")
        if ct.shape != (17, 256, 256):
            raise ValueError("wrong depth or tile size")
        inputs[path.name] = ((ct - ct.mean()) / max(float(ct.std()), 1e-6))[None, None]
    result = {
        "numpy": np.__version__,
        "onnxruntime": ort.__version__,
        "revision": plan["revision"],
        "models": {},
    }
    for name, sha in plan["models"].items():
        filename = name + "_int8_qdq.onnx"
        path = Path("models") / filename
        if path.exists():
            data = path.read_bytes()
        else:
            with urlopen(url + filename, timeout=90) as f:
                data = f.read(50_000_000)
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError("wrong ONNX export: " + name)
        model = ort.InferenceSession(
            data, sess_options=options, providers=["CPUExecutionProvider"]
        )
        del data
        dest = ROOT / name
        dest.mkdir(exist_ok=True)
        for chip, x in inputs.items():
            logits = model.run(None, {model.get_inputs()[0].name: x})[0][0, 0]
            prob = 1 / (1 + np.exp(-np.clip(logits, -40, 40)))
            np.save(dest / chip, prob)
        del model
        report = evaluate(dest)
        result["models"][name] = report
        print(name, report["equal_object"][name], flush=True)
    Path("results").mkdir(exist_ok=True)
    Path("results/bench-lite.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
