"""Warm CPU time: in-memory CT through logits. Excludes model loading and stitching."""

import argparse
import json
import platform
import tempfile
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import onnxruntime as ort
import torch

from bench import ROOT
from bench_precision import verify
from field import cases, reference, regions
from field_infer import export_reference, runner
from rectina import HOME, PLAN, _lite
from robust_mad import robust_u8


def tile_at(c, y, x, size):
    path = ROOT / "ct" / (c["sid"] + ".npy")
    verify(path, c["ct_sha256"])
    return np.load(path, mmap_mode="r")[:, y : y + size, x : x + size]


def measure(name, spec):
    graph = HOME / f"{name}.onnx"
    ck = HOME / f"{name}.pth"
    verify(graph, spec["dynconv"])
    verify(ck, spec["fp32"])
    size = spec["size"]
    meta = {}
    with tempfile.TemporaryDirectory(dir=HOME) as tmp:
        ref = export_reference(
            _lite("model").Local3DStem2DUNet(), ck, [graph], tmp, size, 4, meta
        )
    quant = runner(graph, 4, size)
    lite = _lite("onnx_runner").normalize_stack_robust_mad
    arms = {
        "int8_lite": (quant, lite),
        "int8_hist": (quant, robust_u8),
        "fp32_lite": (ref, lite),
        "fp32_hist": (ref, robust_u8),
    }
    records = []
    order = list(arms)
    for c, _ in cases():
        tiles = list(regions(reference(c) > 0, size))
        y, x = tiles[len(tiles) // 2]
        tile = tile_at(c, y, x, size)
        # Warm each graph, then compare every timed output to its own Lite baseline.
        expected = {run: run(lite(tile)[None, None]) for run in (ref, quant)}
        wall = {k: [] for k in arms}
        cpu = {k: [] for k in arms}
        for k in order + order[::-1]:
            run, normalize = arms[k]
            t, p = perf_counter(), process_time()
            logits = run(normalize(tile)[None, None])
            wall[k].append(1000 * (perf_counter() - t))
            cpu[k].append(process_time() - p)
            if not np.array_equal(expected[run].view("u4"), logits.view("u4")):
                raise ValueError(f"logit mismatch: {name} {c['sid']}")
        order = order[1:] + order[:1]
        records.append({"sid": c["sid"], "y": y, "x": x, "wall_ms": wall, "cpu_s": cpu})
    meta["views"] = records
    meta["stride"] = size * 3 // 4
    meta["median_wall_ms"] = {
        k: float(np.median([np.mean(r["wall_ms"][k]) for r in records])) for k in arms
    }
    meta["median_cpu_s_per_mpx"] = {
        k: float(np.median([np.mean(r["cpu_s"][k]) for r in records]))
        * 1e6
        / meta["stride"] ** 2
        for k in arms
    }
    return meta


def main(output):
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(4)
    rows = {}
    for name, spec in PLAN["models"].items():
        rows[name] = measure(name, spec)
        print(name, rows[name]["median_wall_ms"], flush=True)
    report = {
        "machine": platform.machine(),
        "threads": 4,
        "numpy": np.__version__,
        "ort": ort.__version__,
        "models": rows,
    }
    output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path, help="new JSON file for this CPU")
    main(cli.parse_args().output)
