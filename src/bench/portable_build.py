"""Prepare a transferable inference probe. Models and CT stay out of the source tree."""

import json
from pathlib import Path

import numpy as np

from bench import ROOT
from bench_precision import verify
from field import PLAN, RESULTS, cases, reference
from field_infer import MODELS, readers, sources
from sources import digest, fetch

DEST = Path("data/probe")


def main():
    probe = json.loads(
        Path(__file__).with_name("portability_protocol.json").read_text()
    )
    fetch(
        probe["safe_export_source"], Path("lite_runner.py"), probe["safe_export_sha256"]
    )
    from lite_runner import normalize_stack_zscore, quantize_onnx_int8_dynconv

    DEST.mkdir(parents=True, exist_ok=True)
    samples = {}
    for c, (y, x) in cases():
        sid = c["sid"]
        p = ROOT / "ct" / (sid + ".npy")
        verify(p, c["ct_sha256"])
        a = np.load(p, mmap_mode="r")[:, y : y + 256, x : x + 256]
        samples[sid] = normalize_stack_zscore(np.ascontiguousarray(a))[None, None]
        np.save(DEST / (sid + ".npy"), reference(c)[y : y + 256, x : x + 256])
        if sid == "20260220213127":
            np.save(DEST / "chip.npy", samples[sid])
    np.savez(DEST / "inputs.npz", **samples)
    manifest = {"inputs": digest(DEST / "inputs.npz"), "graphs": {}}
    for name in PLAN["dynconv"]:
        folder = DEST / name
        folder.mkdir(exist_ok=True)
        readers(name, 2, folder, {})
        base = folder / "base.onnx"
        _, static, dyn = [MODELS / Path(url).name for url, _ in sources(name)]
        paths = {"fp32": base, "static": static, "dynconv": dyn}
        if name in probe["safe_models"]:
            safe = folder / "safe.onnx"
            result = quantize_onnx_int8_dynconv(base, safe, avx2_safe=True)
            if result["weight_bits"] != 7 or not result["quantized_convs"]:
                raise ValueError("missing 7-bit control")
            paths["safe"] = safe
        manifest["graphs"][name] = {}
        for key, path in paths.items():
            out = DEST / f"{name}-{key}.onnx"
            if not out.exists():
                out.hardlink_to(path)
            verify(out, digest(path))
            manifest["graphs"][name][key] = digest(out)
        print(name, "ready", flush=True)
    (RESULTS / "portable-inputs.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
