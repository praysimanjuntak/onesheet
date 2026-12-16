"""Evaluate two public 3D readers. Raw input only, one fixed grid, no label file."""

import argparse
import json
from pathlib import Path

import numpy as np

from ct_boxes import acquire, region
from sources import ROOT, fetch

HOME = ROOT / "duet"
UPSTREAM = "https://raw.githubusercontent.com/ScrollPrize/villa/c7de81c8636873ab51e2d16b2b1bedc640914077/vesuvius/src/vesuvius/ink_detection/stos/model.py"
MODEL_SHA = "d9c1266311f870cc3655f632b2aad81e49d253b60cba4fe96f7d57662268bf37"
MODELS = {
    "stos": (
        "https://huggingface.co/scrollprize/stos/resolve/38deedbfaee18939b94ecaac7fc7d9d2bd493e6a/stos-25.57m-linear-fs4.pt",
        "6f6e11ce85b8f0fa744e4d1630354747669bd83b2e9136248b095184558f94ba",
    ),
    "lift9": (
        "https://huggingface.co/AndreBurnt/stos-9um-3d-ink/resolve/9df48e16e2fc901f0dfdf41a263220bb6f4e177a/stos_9um_v11a_ema.pt",
        "e6b551656d56799362a3b44fc0a6d0b6aa2c86adcca5c8fce86e5b1fc0e4153c",
    ),
}


def groups(p):
    # The origin is a function of the native voxel, not the mate or the annotation.
    starts, ix, counts = np.unique(
        np.floor(p / 64).astype(int), axis=0, return_inverse=True, return_counts=True
    )
    boxes = [(start, start + 128) for start in starts * 64 - 32]
    return boxes, np.split(np.argsort(ix), counts.cumsum()[:-1])


def checkpoint(which):
    url, sha = MODELS[which]
    return fetch(url, HOME / f"{which}.pt", sha)


def predict(obj, boxes, ids, points, normals, device):
    import torch
    from vesuvius.ink_detection.stos import model as api

    from sources import digest

    if digest(Path(api.__file__)) != MODEL_SHA:
        raise ValueError(f"use the model implementation pinned at {UPSTREAM}")
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            (1850 << 20) / torch.cuda.get_device_properties(0).total_memory
        )
    readers = {}
    for which in MODELS:
        ck = torch.load(checkpoint(which), weights_only=True, map_location="cpu")
        net = api.stos(api.config_from_settings(ck["settings"]))
        net.load_state_dict(
            {k.removeprefix("_orig_mod."): v for k, v in ck["teacher"].items()},
            strict=True,
        )
        readers[which] = net.to(device).eval()
        del ck
    outputs = {name: np.empty((len(points), 9), "f4") for name in MODELS}
    with torch.inference_mode():
        for box, idx in zip(boxes, ids, strict=True):
            raw = torch.from_numpy(region(obj, box)).to(device)
            valid = raw.reshape(128, 16, 8, 16, 8).amax(dim=(2, 4)) != 0
            valid = valid.repeat_interleave(8, dim=1).repeat_interleave(8, dim=2)
            coords = (
                points[idx, None]
                - box[0].astype("f4")
                + normals[idx, None] * np.arange(-4, 5, dtype="f4")[:, None]
            )
            q = torch.from_numpy(np.rint(coords).reshape(-1, 3)).to(device)
            if not valid[tuple(q.long().T)].all():
                raise ValueError(f"unobserved CT at a query in {box}")
            image = raw[None].float() / 255
            for name, model in readers.items():
                with torch.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=device == "cuda"
                ):
                    field = model(image, valid[None])
                sampled = api.sample_field(field[0].float(), q, model.field_stride)
                p = api.ink_logits(model.ink, sampled).sigmoid()
                outputs[name][idx] = p.reshape(-1, 9).cpu().numpy()
    np.savez_compressed(
        HOME / f"{obj}-volume.npz",
        **{k: v.reshape(-1, 2, 9) for k, v in outputs.items()},
    )
    print(obj, len(boxes), "cubes across", len(points), "points", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("fetch", "predict"))
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    opts = cli.parse_args()
    if opts.action == "fetch":
        for name in MODELS:
            checkpoint(name)
    for obj in ("0841", "1447"):
        with np.load(HOME / f"pack/{obj}-queries.npz") as f:
            p, n = (f[k].reshape(-1, 3) for k in ("zyx", "normal_zyx"))
        boxes, ids = groups(p)
        manifest = HOME / f"{obj}-volume.json"
        data = acquire(obj, boxes)
        if manifest.exists() and data != json.loads(manifest.read_text()):
            raise ValueError("native CT hashes differ")
        if opts.action == "fetch":
            manifest.write_text(json.dumps(data, indent=2) + "\n")
        else:
            predict(obj, boxes, ids, p, n, opts.device)


if __name__ == "__main__":
    main()
