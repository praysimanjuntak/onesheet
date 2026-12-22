"""OneSheet full windows: matched Rectina FP32 vs Lite DynConv, CPU only."""

import argparse
import importlib.util
import json
import platform
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

from bench import ROOT
from bench_precision import verify
from field import RESULTS, cases, predict, reference, separate
from field_score import compare, save, summary
from robust_mad import robust_u8

PROTOCOL = Path(__file__).with_name("rectina_protocol.json")
PLAN = json.loads(PROTOCOL.read_text())
HOME = Path("data/rectina")
METHODS = ("fp32", "dynconv")


def checkpoint(name):
    from sources import fetch

    spec = PLAN["models"][name]
    return fetch(
        f"https://huggingface.co/evilaliv3/rectina/resolve/{PLAN['weights']}/{spec['file']}",
        HOME / f"{name}.pth",
        spec["fp32"],
    )


def _lite(module):
    from sources import fetch

    path = fetch(
        f"https://raw.githubusercontent.com/archie-fox/vesuvius-lite/{PLAN['lite']}/vesuvius_lite/{module}.py",
        HOME / f"lite_{module}.py",
        PLAN[f"{module}_sha256"],
    )
    spec = importlib.util.spec_from_file_location(path.stem, path)
    code = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(code)
    return code


def infer(name, threads):
    import onnx
    import onnxruntime as ort
    import torch

    from field_infer import HUB, export_reference, runner
    from sources import digest, fetch

    lite_model = _lite("model")
    lite_onnx_runner = _lite("onnx_runner")
    spec = PLAN["models"][name]
    size = spec["size"]
    ck = checkpoint(name)
    quant = fetch(
        f"{HUB}{PLAN['exports']}/rectina-{name}-int8.onnx",
        HOME / f"{name}.onnx",
        spec["dynconv"],
    )
    folder = HOME / name
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(threads)
    meta = {
        "protocol_sha256": digest(PROTOCOL),
        "name": name,
        "threads": threads,
        "machine": platform.machine(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "ort": ort.__version__,
        "onnx": onnx.__version__,
        "views": {},
    }
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        ref = export_reference(
            lite_model.Local3DStem2DUNet(), ck, [quant], scratch, size, threads, meta
        )
    readers = [ref, runner(quant, threads, size)]
    print(name, "verified FP32 and shared stem", meta["probe_rmse"], flush=True)
    times = []

    def normalize(tile):
        # Alternate order. The timed region includes indexing the lookup table.
        first, second = lite_onnx_runner.normalize_stack_robust_mad, robust_u8
        flip = len(times) % 2
        if flip:
            first, second = second, first
        t = perf_counter()
        a = first(tile)
        mid = perf_counter()
        b = second(tile)
        end = perf_counter()
        if not np.array_equal(a.view("u4"), b.view("u4")):
            raise ValueError("normalization disagrees with Lite")
        pair = [mid - t, end - mid]
        times.append(pair[::-1] if flip else pair)
        return b

    for c, _ in cases():
        sid = c["sid"]
        path = ROOT / "ct" / f"{sid}.npy"
        verify(path, c["ct_sha256"])
        keep = reference(c) != 0
        start = len(times)
        values = predict(
            np.load(path, mmap_mode="r"), keep, readers, size=size, normalize=normalize
        )
        dest = folder / path.name
        np.save(dest, values)
        meta["views"][sid] = {"tiles": len(times) - start, "sha256": digest(dest)}
        print(name, sid, len(times) - start, "tiles", values.shape, flush=True)
    meta["normalization_median_ms"] = (1000 * np.median(times, axis=0)).tolist()
    meta["normalization_total_s"] = np.sum(times, axis=0).tolist()
    (RESULTS / f"rectina-{name}.json").write_text(json.dumps(meta, indent=2) + "\n")


def replay():
    rows, results = [], {}
    for name, spec in PLAN["models"].items():
        meta = json.loads((RESULTS / f"rectina-{name}.json").read_text())
        verify(PROTOCOL, meta["protocol_sha256"])
        if meta["name"] != name:
            raise ValueError("wrong model")
        group = {"full": [], "outside_mini": []}
        for c, mini in cases():
            sid = c["sid"]
            path = HOME / name / f"{sid}.npy"
            verify(path, meta["views"][sid]["sha256"])
            pred = np.load(path, mmap_mode="r")
            label = reference(c)
            keep = label != 0
            truth = label[keep]
            if pred.shape != (2, c["n"]) or len(truth) != c["n"]:
                raise ValueError(f"unexpected support for {sid}")
            outside = separate(keep, mini, spec["size"])[keep]
            for subset, selected in [("full", slice(None)), ("outside_mini", outside)]:
                y = truth[selected]
                ink = int((y == 2).sum())
                if subset == "outside_mini" and ink in (0, len(y)):
                    continue
                for result in compare(y, pred[:, selected], METHODS):
                    group[subset].append(
                        {
                            "reader": name,
                            "subset": subset,
                            "sid": sid,
                            "scroll": c["scroll"],
                            "support": len(y),
                            "ink": ink,
                            **result,
                        }
                    )
        results[name] = {}
        for subset, samples in group.items():
            rows.extend(samples)
            views = {r["sid"]: r["scroll"] for r in samples}
            results[name][subset] = summary(samples, views, METHODS)
            print(name, subset, results[name][subset]["equal_scroll"])
    save("rectina", rows, results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=[*PLAN["models"], "replay"])
    cli.add_argument("--threads", type=int, default=3)
    args = cli.parse_args()
    if args.model == "replay":
        replay()
    else:
        infer(args.model, args.threads)
