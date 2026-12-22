"""Fine-tune the actual Reader V3 decoder. Two targets share one frozen encoder pass."""

import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HOME = Path("data/v3")
PLAN = json.loads(Path(__file__).with_name("v3_protocol.json").read_text())
P = 384
CORE = Path("data/consensus")
DUET = Path("data/duet")


def load_base(path, sha256=PLAN["sha256"]):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha256:
            raise ValueError(f"incorrect reader checkpoint: {path}")
    return torch.load(path, map_location="cpu", weights_only=True)


def network(path, device, sha256=PLAN["sha256"]):
    from koine_machines.models.make_model import make_model

    ck = load_base(path, sha256)
    net = make_model(ck["config"])
    net.load_state_dict(ck["model"], strict=True)
    net.eval().requires_grad_(False).to(device)
    return (
        nn.Sequential(net.depth_fusion, net.network.shared_encoder),
        nn.Sequential(net.network.shared_decoder, net.network.task_heads["ink"]),
    )


def merge(path, adapter, dest):
    """Apply all decoder aliases to the unmodified public checkpoint, no Villa install needed."""
    ck = load_base(path)
    changed = torch.load(adapter, map_location="cpu", weights_only=True)
    if changed["base"] != PLAN["sha256"]:
        raise ValueError("adapter targets a different reader")
    expected = {}
    for i, prefix in enumerate(("network.shared_decoder.", "network.task_heads.ink.")):
        expected.update(
            {f"{i}." + k[len(prefix) :]: k for k in ck["model"] if k.startswith(prefix)}
        )
    if changed["decoder"].keys() != expected.keys():
        raise ValueError("incomplete decoder")
    for key, name in expected.items():
        w = changed["decoder"][key]
        if w.shape != ck["model"][name].shape or not torch.isfinite(w).all():
            raise ValueError(name)
        ck["model"][name] = w
    ck["onesheet"] = {k: v for k, v in changed.items() if k != "decoder"}
    torch.save(ck, dest)


def statistics(a):
    """Villa's 1/99-percentile clip and median/MAD on uint8, from one histogram."""
    hist = np.bincount(a.ravel(), minlength=256)
    cdf = hist.cumsum()
    ranks = (a.size - 1) * np.array([0.01, 0.5, 0.99])
    low = np.searchsorted(cdf, np.floor(ranks), side="right")
    high = np.searchsorted(cdf, np.ceil(ranks), side="right")
    lo, med, hi = low + (high - low) * (ranks % 1)
    residual = np.abs(np.clip(np.arange(256), lo, hi) - med)
    idx = np.argsort(residual)
    mid = np.searchsorted(
        hist[idx].cumsum(), [(a.size - 1) // 2, a.size // 2], side="right"
    )
    scale = 1.4826 * residual[idx[mid]].mean()
    if scale < 1e-6:
        scale = float(np.std(a, dtype=np.float32)) or 1.0
    return float(lo), float(hi), float(med), float(scale)


def tensor(a, device):
    lo, hi, med, scale = statistics(a)
    x = torch.from_numpy(np.ascontiguousarray(a)).to(device, non_blocking=True).float()
    return x.clamp_(lo, hi).sub_(med).div_(scale)[None, None]


def transform(x, code):
    if code & 4:
        x = x.transpose(-2, -1)
    dims = [d for bit, d in ((1, -1), (2, -2)) if code & bit]
    return x.flip(dims) if dims else x


def objective(logits, mask, weight):
    y = (mask == 2).float()
    p = logits.float().sigmoid()
    ce = F.binary_cross_entropy_with_logits(
        logits.float(), y * 0.5 + 0.25, reduction="none"
    )
    dice = (2 * (weight * p * y).sum() + 1) / ((weight * (p + y)).sum() + 1)
    return (ce * weight).sum() / weight.sum() + 1 - dice


def anchored(logits, mask, frozen, strength, weight=None):
    """Supervise nonzero classes only. Preserve original logits even in holes."""
    ce = F.binary_cross_entropy_with_logits(
        logits.float(), (mask == 2).float() * 0.5 + 0.25, reduction="none"
    )
    keep = mask != 0
    if weight is not None:
        keep = weight * keep
    return (ce * keep).sum() / keep.sum() + strength * F.mse_loss(
        logits.float(), frozen.float()
    )


def samples(n, seed, epochs):
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        for i in rng.permutation(n):
            yield int(i), int(rng.integers(5)), int(rng.integers(8))


def train(encoder, base, device, seed, out, plan):
    train_dir = HOME / "train"
    tiles = json.loads((train_dir / "tiles.json").read_text())
    arrays = {
        s: np.load(train_dir / f"{s}.npy", mmap_mode="c")
        for s in {r["sid"] for r in tiles}
    }
    arms = plan["arms"]
    core = soft = None
    if "core" in arms:
        with np.load(CORE / "pack/targets.npz") as f:
            core = f["labels"]
        if core.shape != (len(tiles), P, P):
            raise ValueError("mismatched core crop set")
    if "soft" in arms:
        with np.load(DUET / "soft/tiles.npz") as f:
            soft = f["quarters"]
        if soft.shape != (len(tiles), P, P) or soft.max() > 4:
            raise ValueError("mismatched confidence crop set")
        for i, row in enumerate(tiles):
            if not np.array_equal(
                soft[i] > 0, arrays[row["sid"]][row["index"], 22] > 0
            ):
                raise ValueError(f"weight support mismatch: {row}")
    heads = [copy.deepcopy(base).train().requires_grad_(True) for _ in arms]
    optimizers = [
        torch.optim.AdamW(
            h.parameters(), lr=plan["lr"], weight_decay=0.01, foreach=False
        )
        for h in heads
    ]
    batch = plan["batch"]
    total = len(tiles) * plan["epochs"] // batch
    if len(tiles) % batch or total < 1:
        raise ValueError("incomplete batches")
    warmup = max(1, round(total * 0.05))
    stats = []
    acc = torch.zeros(len(arms), device=device)
    start = time.monotonic()
    for k, (i, z, aug) in enumerate(samples(len(tiles), seed, plan["epochs"]), 1):
        row = tiles[i]
        tile = arrays[row["sid"]][row["index"]]
        x = transform(tensor(tile[z : z + 17], device), aug)
        if soft is not None:
            registered = transform(torch.from_numpy(tile[22]).to(device), aug)
            masks = [registered, registered]
            weight = transform(torch.from_numpy(soft[i]).to(device), aug)
        elif core is None:
            masks = transform(torch.from_numpy(tile[21:23]).to(device), aug)
            weight = (masks[0] != 0).float() + 3 * (masks[0] != masks[1]).float()
        else:
            masks = [
                transform(torch.from_numpy(m).to(device), aug)
                for m in (tile[22], core[i])
            ]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            features = encoder(x)
            if "anchor" in plan:
                frozen = base(features)[0, 0]
            for j, h in enumerate(heads):
                logits = h(features)[0, 0]
                if "anchor" not in plan:
                    loss = objective(logits, masks[j], weight)
                else:
                    loss = anchored(
                        logits,
                        masks[j],
                        frozen,
                        plan["anchor"],
                        weight if arms[j] == "soft" else None,
                    )
                acc[j] += loss.detach()
                (loss / batch).backward()
        if k % batch:
            continue
        step = k // batch
        multiplier = (
            step / warmup
            if step <= warmup
            else (1 + math.cos(math.pi * (step - warmup) / (total - warmup))) / 2
        )
        for opt, h in zip(optimizers, heads, strict=True):
            nn.utils.clip_grad_norm_(h.parameters(), 1.0, error_if_nonfinite=True)
            opt.param_groups[0]["lr"] = plan["lr"] * multiplier
            opt.step()
            opt.zero_grad(set_to_none=True)
        if step % 32 == 0 or step == total:
            prev = stats[-1]["step"] if stats else 0
            means = (acc / ((step - prev) * batch)).tolist()
            stats.append(dict(step=step, **dict(zip(arms, means, strict=True))))
            print(seed, stats[-1], round(time.monotonic() - start, 1), "s", flush=True)
            acc.zero_()
    for arm, h in zip(arms, heads, strict=True):
        ck = {
            "base": PLAN["sha256"],
            "arm": arm,
            "seed": seed,
            "steps": total,
            "decoder": h.state_dict(),
        }
        torch.save(ck, out / f"{arm}-{seed}.pt")
    (out / f"train-{seed}.json").write_text(json.dumps(stats, indent=2) + "\n")


@torch.inference_mode()
def predict(encoder, base, device, out, plan, test):
    readers = {"base": base}
    for name in plan["arms"]:
        for seed in plan["seeds"]:
            key = f"{name}-{seed}"
            overlay = torch.load(
                out / f"{key}.pt", map_location="cpu", weights_only=True
            )
            if (overlay["arm"], overlay["seed"], overlay["base"]) != (
                name,
                seed,
                PLAN["sha256"],
            ):
                raise ValueError(key)
            h = copy.deepcopy(base)
            h.load_state_dict(overlay["decoder"], strict=True)
            readers[key] = h
    predict_views(
        encoder, readers, device, out.parent / "maps", test, plan.get("tta", [0])
    )


@torch.inference_mode()
def predict_views(encoder, readers, device, dest, test, flips):
    win = np.hanning(P).astype("f4")
    blend = np.maximum(np.outer(win, win) / win.max() ** 2, 0.001)
    dest.mkdir(exist_ok=True)
    for c in json.loads((test / "cases.json").read_text()):
        sid = c["sid"]
        vol = np.load(test / f"{sid}.npy", mmap_mode="c")
        norm = np.zeros(c["shape"], dtype="f4")
        summed = np.zeros((len(readers), *norm.shape), dtype="f4")
        mirrored = np.zeros_like(summed) if len(flips) > 1 else None
        for y, x in c["tiles"]:
            region = np.s_[y : y + P, x : x + P]
            tile = vol[:, y : y + P, x : x + P]
            if not tile.any():
                continue
            image = tensor(tile, device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                for flip in flips:
                    features = encoder(transform(image, flip))
                    scores = (
                        torch.cat([h(features) for h in readers.values()])[:, 0]
                        .float()
                        .sigmoid()
                    )
                    scores = transform(scores, flip)
                    if flip == 0:
                        summed[:, y : y + P, x : x + P] += scores.cpu().numpy() * blend
                        pooled = scores
                    else:
                        pooled = pooled + scores
                if mirrored is not None:
                    mirrored[:, y : y + P, x : x + P] += (
                        pooled / len(flips)
                    ).cpu().numpy() * blend
            norm[region] += blend
        labels = np.load(test / f"{sid}-labels.npy", mmap_mode="r")
        if np.any((labels > 0) & (norm == 0)):
            raise ValueError(f"bad coverage: {sid}")
        norm[norm == 0] = 1
        for suffix, values in [("", summed), ("-tta", mirrored)]:
            if values is None:
                continue
            if not np.isfinite(values).all():
                raise ValueError(f"invalid map: {sid}")
            for name, a in zip(readers, values, strict=True):
                np.save(
                    dest / f"{sid}-{name}{suffix}.npy",
                    np.rint(a / norm * 65535).astype("u2"),
                )
        print(sid, len(c["tiles"]), "tiles", flush=True)
        del summed, mirrored, values, a


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, default=HOME / "base.pth")
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    cli.add_argument(
        "--cuda-mib",
        type=int,
        help="limit PyTorch allocator; leave headroom for CUDA runtime",
    )
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument(
        "--duet", action="store_true", help="registered vs soft weighting"
    )
    mode.add_argument(
        "--argus", action="store_true", help="Duet: stock Argus V3 inference"
    )
    mode.add_argument(
        "--core",
        action="store_true",
        help="matched registered vs uncertainty-filtered decoder trial",
    )
    cmds = cli.add_subparsers(dest="action", required=True)
    t = cmds.add_parser("train")
    t.add_argument("seed", type=int, choices=PLAN["seeds"])
    p = cmds.add_parser("predict")
    p.add_argument(
        "--fresh", action="store_true", help="use held-out 0306B and 0846B renders"
    )
    m = cmds.add_parser("merge")
    m.add_argument("adapter", type=Path)
    m.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.argus and args.action != "predict":
        cli.error("--argus is inference only")
    if args.action == "merge":
        merge(args.base, args.adapter, args.output)
        return
    if args.device == "cuda" and args.cuda_mib:
        torch.cuda.set_per_process_memory_fraction(
            (args.cuda_mib << 20) / torch.cuda.get_device_properties(0).total_memory
        )
    torch.manual_seed(getattr(args, "seed", 0))
    plan, home, sha = PLAN, HOME, PLAN["sha256"]
    if args.core:
        plan, home = (
            json.loads(Path(__file__).with_name("core_protocol.json").read_text()),
            CORE,
        )
    if args.duet or args.argus:
        plan, home = (
            json.loads(Path(__file__).with_name("duet_protocol.json").read_text()),
            DUET,
        )
    if args.argus:
        args.base, sha = DUET / "argus-v3.pth", plan["argus_sha256"]
        home = DUET / "argus"
        plan["arms"] = []
    out = home / "adapters"
    out.mkdir(parents=True, exist_ok=True)
    encoder, base = network(args.base, args.device, sha)
    if args.action == "train":
        train(encoder, base, args.device, args.seed, out, plan)
    else:
        test = CORE / "fresh" if args.fresh else HOME / "test"
        predict(encoder, base, args.device, out, plan, test)
    if args.device == "cuda":
        print(
            "peak reserved MiB", torch.cuda.max_memory_reserved() // 2**20, flush=True
        )


if __name__ == "__main__":
    main()
