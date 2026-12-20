"""Train from CT alone; the three supervision draws see the same chips and transforms."""

import argparse
import hashlib
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pack import write_json
from rescue_data import HOME, TRAIN
from rescue_targets import ARMS, TARGETS
from rescue_test_data import CT_PROTOCOL, PLAN, TEST
from score import OUT
from sources import digest

WEIGHTS = HOME / "weights"


def channels(ct):
    if ct.dtype != np.uint8 or ct.shape[1:] != (17, 128, 128):
        raise ValueError("expected uint8 17-layer chips")
    x = (torch.from_numpy(ct).float() - 96) / 48
    mean = F.avg_pool2d(x, 4)
    spread = (F.avg_pool2d(x.square(), 4) - mean.square()).clamp_min_(0).sqrt_()
    return torch.cat((mean, spread), dim=1)


def network():
    layers = []
    for i in range(4):
        layers.extend(
            (
                nn.Conv2d(34 if i == 0 else 16, 16, 3, padding=1, bias=False),
                nn.GroupNorm(4, 16),
                nn.SiLU(),
            )
        )
    return nn.Sequential(
        *layers,
        nn.Conv2d(16, 1, 1),
        nn.Upsample(size=128, mode="bilinear", align_corners=False),
    )


def training():
    source = json.loads((OUT / "rescue-manifest.json").read_text())
    xs, targets = [], []
    with np.load(TARGETS / "alignment.npz") as f:
        rows = f["group"]
        offsets = f["offsets"]
        loc = [f[a + "_yx"] for a in ARMS]
    j = 0
    for sid, meta in source["segments"].items():
        p = TRAIN / (sid + ".npz")
        if meta["scroll"] != "0814" or digest(p) != meta["chips_sha256"]:
            raise ValueError("unexpected training object or chip")
        with np.load(p) as f:
            xs.append(channels(f["ct"]))
        for k in range(len(xs[-1])):
            y = np.full((len(ARMS), 128, 128), -1, "i1")
            for code, label in enumerate(("no_ink", "ink")):
                if rows[j] != f"{sid}:{k}:{label}":
                    raise ValueError("incorrect target alignment")
                ids = slice(*offsets[j : j + 2])
                for m, points in zip(y, loc, strict=True):
                    m[tuple(points[ids].T)] = code
                    if (m == code).sum() != ids.stop - ids.start:
                        raise ValueError("duplicate chip target")
                j += 1
            targets.append(y)
    if j != len(rows):
        raise ValueError("unused training labels")
    return torch.cat(xs), torch.from_numpy(np.stack(targets)).float()


def augment(t, code):
    if code & 4:
        t = t.transpose(-2, -1)
    dims = [d for bit, d in [(1, -2), (2, -1)] if code & bit]
    return t.flip(dims) if dims else t


def train():
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    x, labels = training()
    batch = PLAN["batch"]
    rows = []
    for seed in PLAN["seeds"]:
        rng = np.random.default_rng(seed)
        schedule = [
            (ix, int(rng.integers(8)))
            for _ in range(PLAN["epochs"])
            for ix in np.array_split(rng.permutation(len(x)), len(x) // batch)
        ]
        h = hashlib.sha256()
        for ix, code in schedule:
            h.update(ix.astype("<i4").tobytes() + bytes([code]))
        for a, arm in enumerate(ARMS):
            torch.manual_seed(seed)
            net = network()
            opt = torch.optim.AdamW(net.parameters(), lr=PLAN["lr"])
            lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(schedule))
            losses = []
            for ix, code in schedule:
                opt.zero_grad(set_to_none=True)
                out = net(augment(x[ix], code))[:, 0]
                y = augment(labels[ix, a], code)
                valid = y >= 0
                loss = F.binary_cross_entropy_with_logits(out[valid], y[valid])
                loss.backward()
                opt.step()
                lr.step()
                losses.append(loss.item())
            if not np.isfinite(losses).all():
                raise ValueError("nonfinite training loss")
            path = WEIGHTS / f"{arm}-{seed}.pt"
            torch.save(net.state_dict(), path)
            rows.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "schedule_sha256": h.hexdigest(),
                    "sha256": digest(path),
                    "loss": losses,
                }
            )
            print(
                seed,
                arm,
                "final epoch loss",
                np.mean(losses[-len(schedule) // PLAN["epochs"] :]),
                flush=True,
            )
    write_json(
        OUT / "rescue-ct-fit.json",
        {"protocol_sha256": digest(CT_PROTOCOL), "steps": len(schedule), "runs": rows},
    )


@torch.inference_mode()
def predict():
    info = json.loads((OUT / "rescue-ct-fit.json").read_text())
    if info["protocol_sha256"] != digest(CT_PROTOCOL):
        raise ValueError("changed training protocol")
    models = {}
    for r in info["runs"]:
        key = f"{r['arm']}-{r['seed']}"
        path = WEIGHTS / (key + ".pt")
        if digest(path) != r["sha256"]:
            raise ValueError(f"wrong weights: {key}")
        net = network().eval()
        net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        models[key] = net
    for s in json.loads((TEST / "sources.json").read_text()):
        sid = s["sid"]
        path = TEST / (sid + ".npz")
        if s["scroll"] not in {"0009B", "0841"} or digest(path) != s["sha256"]:
            raise ValueError("wrong evaluation input")
        with np.load(path) as f:
            x = channels(f["ct"])
        scores = {k: net(x)[:, 0].numpy() for k, net in models.items()}
        np.savez_compressed(TEST / (sid + "-logits.npz"), **scores)
        print(sid, len(x), "scored", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["train", "predict"])
    args = cli.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if args.mode == "train":
        train()
    else:
        predict()
