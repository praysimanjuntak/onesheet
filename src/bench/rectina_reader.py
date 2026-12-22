"""Read a [17,H,W] uint8 .npy surface stack with the full-window FP32 CPU recipe."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from bench_precision import verify
from field import RESULTS, predict
from field_infer import export_reference, runner
from rectina import HOME, PLAN, _lite, checkpoint
from robust_mad import robust_u8


def reader(name, threads):
    size = PLAN["models"][name]["size"]
    expected = json.loads((RESULTS / f"rectina-{name}.json").read_text())[
        "fp32_graph_sha256"
    ]
    graph = HOME / f"{name}-fp32.onnx"
    if graph.exists():
        verify(graph, expected)
        return runner(graph, threads, size)

    import torch

    torch.set_num_threads(threads)
    ck = checkpoint(name)
    meta = {}
    with tempfile.TemporaryDirectory(dir=HOME) as tmp:
        run = export_reference(
            _lite("model").Local3DStem2DUNet(), ck, (), tmp, size, threads, meta
        )
        # A different exporter can pass the PyTorch control but produce different bytes.
        if meta["fp32_graph_sha256"] == expected:
            (Path(tmp) / "base.onnx").replace(graph)
        else:
            print("FP32 probe passed; non-identical graph used once, not cached")
        return run


def main(src, out, name, threads):
    if threads < 1:
        raise ValueError("expected at least one CPU thread")
    if out.exists():
        raise FileExistsError(out)
    ct = np.load(src, mmap_mode="r")
    size = PLAN["models"][name]["size"]
    if (
        ct.ndim != 3
        or ct.shape[0] != 17
        or min(ct.shape[1:]) < size
        or ct.dtype != np.uint8
    ):
        raise ValueError(f"expected uint8 [17,H,W], both dimensions at least {size}")
    keep = np.broadcast_to(True, ct.shape[1:])
    values = predict(ct, keep, [reader(name, threads)], size=size, normalize=robust_u8)
    with out.open("xb") as f:
        np.save(f, values.reshape(keep.shape))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("ct", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--model", choices=PLAN["models"], default="m6")
    cli.add_argument("--threads", type=int, default=4)
    args = cli.parse_args()
    main(args.ct, args.output, args.model, args.threads)
