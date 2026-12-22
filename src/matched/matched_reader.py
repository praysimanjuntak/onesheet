"""Matched 3D reader: identical 9-cubes and schedule, original versus registered labels."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from duet import SCROLLS
from pack import write_json
from score import OUT
from sources import ROOT, digest

HOME = ROOT / "matched"
PROTOCOL = Path(__file__).with_name("matched_protocol.json")
PLAN = json.loads(PROTOCOL.read_text())
CHUNK = 2048


def model():
    """CPU reader for normalized float32 [B, 1, 9, 9, 9]; returns logits [B].

    Valid convolutions shrink 9 -> 7 -> 3 -> 1 voxels, then one linear logit.
    """
    return nn.Sequential(
        nn.Conv3d(1, 8, 3),
        nn.SiLU(),
        nn.Conv3d(8, 12, 3, stride=2),
        nn.SiLU(),
        nn.Conv3d(12, 16, 3),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(16, 1),
        nn.Flatten(0),
    )


def normalize(cubes):
    """uint8 ZYX CT [..., 9, 9, 9] as the model's float32 [B, 1, 9, 9, 9] input."""
    x = np.asarray(cubes).astype("f4").reshape(-1, 1, 9, 9, 9)
    return torch.from_numpy(x).sub_(96).div_(40)


def load(key):
    """A trained arm such as "registered-42", in eval mode for logits()."""
    net = model()
    net.load_state_dict(
        torch.load(HOME / f"{key}.pt", map_location="cpu", weights_only=True)
    )
    return net.eval()


@torch.inference_mode()
def logits(net, cubes):
    """One untransformed pass per uint8 cube [..., 9, 9, 9], read a chunk at a time."""
    flat = cubes.reshape(-1, 9, 9, 9)
    out = np.empty(len(flat), "f4")
    for i in range(0, len(flat), CHUNK):
        out[i : i + CHUNK] = net(normalize(flat[i : i + CHUNK])).numpy()
    return out.reshape(cubes.shape[:-3])


def train():
    with np.load(HOME / "points.npz") as f:
        selected = f["selected"]
        targets = {arm: f[arm][selected].astype("f4") for arm in PLAN["arms"]}
    cubes = np.load(HOME / "train.npy")
    if cubes.shape != (int(selected.sum()), 9, 9, 9) or cubes.dtype != np.uint8:
        raise ValueError("train.npy must hold uint8 9-cubes in points[selected] order")
    n, batch = len(cubes), PLAN["batch"]
    steps = -(-n // batch)
    runs = []
    for seed in PLAN["seeds"]:
        for arm in PLAN["arms"]:
            # Reset both generators: equal weights, point order and batch transforms.
            torch.manual_seed(seed)
            net = model()
            initial = hashlib.sha256(
                b"".join(t.numpy().tobytes() for t in net.state_dict().values())
            ).hexdigest()
            opt = torch.optim.AdamW(net.parameters(), lr=PLAN["lr"], weight_decay=0.01)
            rng = np.random.default_rng(seed)
            y = targets[arm]
            history = []
            clock = time.monotonic()
            for epoch in range(1, PLAN["epochs"] + 1):
                order = rng.permutation(n)
                total = 0.0
                for i in range(0, n, batch):
                    ids = order[i : i + batch]
                    flip = rng.random(4) < 0.5
                    x = normalize(cubes[ids])
                    dims = (np.flatnonzero(flip[:3]) + 2).tolist()
                    if dims:
                        x = x.flip(dims)
                    if flip[3]:
                        x = x.transpose(3, 4)
                    loss = F.binary_cross_entropy_with_logits(
                        net(x), torch.from_numpy(y[ids])
                    )
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    total += loss.item() * len(ids)
                history.append(
                    {"epoch": epoch, "samples": n, "batches": steps, "loss": total / n}
                )
                print(
                    arm,
                    seed,
                    history[-1],
                    f"{time.monotonic() - clock:.0f} s",
                    flush=True,
                )
            path = HOME / f"{arm}-{seed}.pt"
            torch.save(net.state_dict(), path)
            runs.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "initial_sha256": initial,
                    "sha256": digest(path),
                    "epochs": history,
                }
            )
    write_json(
        OUT / "matched-fit.json",
        {
            "protocol_sha256": digest(PROTOCOL),
            "inputs_sha256": {
                p.name: digest(p) for p in (HOME / "points.npz", HOME / "train.npy")
            },
            "samples": n,
            "changed": int((targets["original"] != targets["registered"]).sum()),
            "ink": {arm: int(v.sum()) for arm, v in targets.items()},
            "epochs": PLAN["epochs"],
            "batch": batch,
            "batches_per_epoch": steps,
            "optimizer": f"AdamW, constant lr {PLAN['lr']}, weight decay 0.01",
            "loss": "unweighted binary cross-entropy, batch mean",
            "normalization": "(x - 96) / 40",
            "augmentation": "per batch: flip Z, Y, X and transpose Y/X, each p = 0.5",
            "parameters": sum(p.numel() for p in net.parameters()),
            "torch": torch.__version__,
            "threads": torch.get_num_threads(),
            "runs": runs,
        },
    )


def predict():
    keys = [f"{arm}-{seed}" for seed in PLAN["seeds"] for arm in PLAN["arms"]]
    nets = {key: load(key) for key in keys}
    for obj in SCROLLS:
        cubes = np.load(HOME / f"{obj}.npy", mmap_mode="r")
        if cubes.shape[1:] != (2, 9, 9, 9) or cubes.dtype != np.uint8:
            raise ValueError(f"{obj}.npy must hold uint8 (pairs, 2, 9, 9, 9)")
        scores = {key: logits(net, cubes) for key, net in nets.items()}
        if not all(np.isfinite(s).all() for s in scores.values()):
            raise ValueError(f"nonfinite logits for {obj}")
        np.savez_compressed(HOME / f"{obj}-logits.npz", **scores)
        print(obj, len(cubes), "pairs scored by", *keys, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "predict"))
    mode = parser.parse_args().mode
    torch.set_num_threads(2)
    (train if mode == "train" else predict)()


if __name__ == "__main__":
    main()
