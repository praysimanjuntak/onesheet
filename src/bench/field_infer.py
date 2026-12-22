"""Run one complete model family on the same ONNX CPU runtime, without calibration."""

import argparse
import json
import platform
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort

from bench import ROOT
from bench_precision import PROTOCOL, verify
from field import HOME, METHODS, PLAN, RESULTS, SIZE, cases, predict, reference
from sources import digest, fetch

MODELS = Path("models")
ORIGINAL = json.loads(PROTOCOL.read_text())
STATIC = json.loads(Path(__file__).with_name("bench_protocol.json").read_text())
HUB = "https://huggingface.co/archie-fox/vesuvius-lite-onnx/resolve/"


def sources(name):
    spec = ORIGINAL["checkpoints"][name]
    yield spec["url"], spec["sha256"]
    yield f"{HUB}{STATIC['revision']}/{name}_int8_qdq.onnx", STATIC["models"][name]
    yield (
        f"{HUB}{PLAN['revision']}/{name.replace('_', '-')}-int8.onnx",
        PLAN["dynconv"][name],
    )


def runner(path, threads, size=SIZE):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    sess = ort.InferenceSession(
        str(path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    (inp,) = sess.get_inputs()
    shapes = ([1, 1, 17, size, size], ["batch", 1, 17, "height", "width"])
    if inp.shape not in shapes or sess.get_providers() != ["CPUExecutionProvider"]:
        raise ValueError("wrong graph or execution provider")
    return lambda a: sess.run(None, {inp.name: a})[0][0, 0]


def readers(name, threads, folder, meta):
    verify(Path("lite_model.py"), ORIGINAL["model_sha256"])
    from lite_model import Local3DStem2DUNet

    ck, static, dynamic = [
        fetch(url, MODELS / Path(url).name, sha) for url, sha in sources(name)
    ]
    ref = export_reference(
        Local3DStem2DUNet(), ck, (static, dynamic), folder, SIZE, threads, meta
    )
    return ref, runner(static, threads), runner(dynamic, threads)


def export_reference(net, ck, graphs, folder, size, threads, meta):
    import torch

    net.eval()
    state = torch.load(ck, map_location="cpu", weights_only=True)["model"]
    net.load_state_dict(state, strict=True)
    for file in graphs:
        raw = file.read_bytes()
        for layer in ("features.0", "features.3", "attention_logits"):
            if state[f"depth_fusion.{layer}.weight"].numpy().tobytes() not in raw:
                raise ValueError("different depth weights: " + str(file))
        del raw
    del state
    graph = Path(folder) / "base.onnx"
    # The legacy opset-18 exporter matches the published Lite recipe.
    probe = torch.randn(
        (1, 1, 17, size, size), generator=torch.Generator().manual_seed(22)
    )
    torch.onnx.export(
        net,
        probe,
        graph,
        opset_version=18,
        dynamo=False,
        input_names=["ct_slab"],
        output_names=["ink_logits"],
    )
    with torch.inference_mode():
        truth = net(probe)[0, 0].numpy()
    del net
    ref = runner(graph, threads, size)
    trial = ref(probe.numpy())
    rmse = float(np.mean((trial - truth) ** 2) ** 0.5)
    if not np.isfinite(rmse) or rmse > 0.001 * float(truth.std()):
        raise ValueError(f"FP32 export control failed: {rmse}")
    meta.update(
        probe_rmse=rmse,
        probe_logit_std=float(truth.std()),
        fp32_graph_sha256=digest(graph),
    )
    return ref


def main(name, threads):
    import onnx
    import torch

    inputs = list(cases())
    torch.set_num_threads(threads)
    meta = {
        "reader": name,
        "arms": METHODS,
        "input_sha256": dict(sources(name)),
        "protocol_sha256": digest(Path(__file__).with_name("field_protocol.json")),
        "machine": platform.machine(),
        "threads": threads,
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "onnx": onnx.__version__,
        "ort": ort.__version__,
        "scores": {},
    }
    folder = HOME / name
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        runs = readers(name, threads, scratch, meta)
    print(name, "FP32 export verified", meta["probe_rmse"], flush=True)
    for c, _ in inputs:
        sid = c["sid"]
        mask = reference(c) != 0
        path = ROOT / "ct" / (sid + ".npy")
        verify(path, c["ct_sha256"])
        out = folder / (sid + ".npy")
        scores = predict(np.load(path, mmap_mode="r"), mask, runs)
        if scores.shape != (len(METHODS), c["n"]):
            raise ValueError("incomplete evaluation support")
        np.save(out, scores)
        meta["scores"][sid] = digest(out)
        print(name, sid, "done", scores.shape[1], flush=True)
    (RESULTS / f"field-{name}.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=PLAN["dynconv"])
    cli.add_argument("--threads", type=int, default=2)
    args = cli.parse_args()
    main(args.model, args.threads)
