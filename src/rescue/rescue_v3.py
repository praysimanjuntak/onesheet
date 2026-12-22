"""Fine-tune two copies of Reader V3 on the v0.8 paired V4 masks. CT-only inference."""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from rescue_context import PLAN, RUN, TEST
from sources import digest
from v3_reader import PLAN as V3
from v3_reader import anchored, network, predict, tensor, transform

ROOT = RUN.parent
OUT = RUN / "adapters"


def validate_pair(ct, masks):
    if (
        ct.shape[1:] != (17, 128, 128)
        or masks.shape != (len(ct), 2, 128, 128)
        or ct.dtype != np.uint8
        or masks.dtype != np.uint8
    ):
        raise ValueError("expected paired uint8 Rescue inputs")
    if masks.max() > 2 or not masks.any((2, 3)).all():
        raise ValueError("invalid or empty supervision")
    for code in (1, 2):
        n = (masks == code).sum((2, 3))
        if not np.array_equal(n[:, 0], n[:, 1]):
            raise ValueError("unequal chip/class quotas")
    a, b = masks[:, 0], masks[:, 1]
    if ((a != b) & (a > 0) & (b > 0)).any() or (masks.any(1) & ~ct.any(1)).any():
        raise ValueError("label flip or missing CT")


def shards():
    path = Path("results/rescue-manifest.json")
    if (
        digest(path)
        != "87cbb1641bb2b9e93920641c3742ed511de1f8f6de1309a11a4bb8eee93389d3"
    ):
        raise ValueError("expected the released v0.8 Rescue manifest")
    info = json.loads(path.read_text())
    count = 0
    for name, sha in PLAN["v4_sha256"].items():
        spec = info["segments"][name[:14]]
        ct_path = ROOT / "train" / name
        target_path = ROOT / "v4" / name
        source_sha = spec[
            "extra_sha256" if name.endswith("-extra.npz") else "chips_sha256"
        ]
        if (
            spec["scroll"] != "0814"
            or digest(ct_path) != source_sha
            or digest(target_path) != sha
        ):
            raise ValueError("changed training shard: " + name)
        with np.load(ct_path) as x, np.load(target_path) as y:
            origins = x["origin_yx"]
            np.testing.assert_array_equal(origins, y["origin_yx"])
            ct = x["ct"]
            masks = np.stack([y[k] for k in PLAN["arms"]], axis=1)
        validate_pair(ct, masks)
        count += len(ct)
        yield name[:14], origins, ct, masks
    if count != info["chips"]:
        raise ValueError("incomplete training support")


def training():
    return [
        pair for _, _, ct, masks in shards() for pair in zip(ct, masks, strict=True)
    ]


def verify_test():
    cases = json.loads((TEST / "cases.json").read_text())
    if (
        len(cases) != len(PLAN["views"])
        or {c["sid"]: c["scroll"] for c in cases} != PLAN["views"]
    ):
        raise ValueError("wrong test population")
    for c in cases:
        sid = c["sid"]
        if digest(TEST / (sid + ".npy")) != PLAN["ct_sha256"][sid]:
            raise ValueError("wrong native CT: " + sid)
        if digest(TEST / (sid + "-labels.npy")) != PLAN["label_sha256"][sid]:
            raise ValueError("wrong label grid: " + sid)


def center(logits):
    # Only the original 128px center contributes to either loss, including the anchor.
    start = (logits.shape[-1] - 128) // 2
    return logits[0, 0, start : start + 128, start : start + 128]


def train(encoder, base, device, pairs, seed, arms, out, protocol):
    out.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(pairs))
    transforms = rng.integers(8, size=len(pairs))
    schedule = np.stack([indices, transforms], axis=1)
    heads = [copy.deepcopy(base).train().requires_grad_(True) for _ in arms]
    optimizers = [
        torch.optim.AdamW(
            h.parameters(), lr=PLAN["lr"], weight_decay=0.01, foreach=False
        )
        for h in heads
    ]
    batch = PLAN["batch"]
    steps = math.ceil(len(pairs) / batch)
    warmup = max(1, round(steps * 0.05))
    log = []
    for step, start in enumerate(range(0, len(pairs), batch), 1):
        block = schedule[start : start + batch]
        losses = torch.zeros(len(heads), device=device)
        for i, code in block:
            ct, masks = pairs[i]
            image = transform(tensor(ct, device), code)
            labels = transform(torch.from_numpy(masks).to(device), code)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                features = encoder(image)
                original = center(base(features))
                for j, h in enumerate(heads):
                    loss = anchored(
                        center(h(features)), labels[j], original, PLAN["anchor"]
                    )
                    losses[j] += loss.detach()
                    (loss / len(block)).backward()
        scale = (
            step / warmup
            if step <= warmup
            else (1 + math.cos(math.pi * (step - warmup) / (steps - warmup))) / 2
        )
        for opt, h in zip(optimizers, heads, strict=True):
            torch.nn.utils.clip_grad_norm_(h.parameters(), 1, error_if_nonfinite=True)
            opt.param_groups[0]["lr"] = scale * PLAN["lr"]
            opt.step()
            opt.zero_grad(set_to_none=True)
        log.append((losses / len(block)).tolist())
        if step % 64 == 0 or step == steps:
            print(step, steps, log[-1], flush=True)
    result = {
        "seed": seed,
        "arms": arms,
        "steps": steps,
        "chips": len(pairs),
        "base_sha256": V3["sha256"],
        "schedule_sha256": hashlib.sha256(schedule.astype("<i4").tobytes()).hexdigest(),
        "protocol_sha256": digest(protocol),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "adapters": {},
        "losses": log,
    }
    for arm, head in zip(arms, heads, strict=True):
        path = out / f"{arm}-{seed}.pt"
        torch.save(
            {
                "arm": arm,
                "seed": seed,
                "steps": steps,
                "base": V3["sha256"],
                "decoder": head.state_dict(),
            },
            path,
        )
        result["adapters"][path.name] = digest(path)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("fit", "predict", "fit-predict", "check"))
    cli.add_argument("--base", type=Path, default=Path("data/v3/base.pth"))
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    cli.add_argument("--cuda-mib", type=int, default=6144)
    args = cli.parse_args()
    if args.action != "fit":
        verify_test()
    if args.action != "predict":
        pairs = training()
    if args.action == "check":
        print("Verified paired training inputs and all held-out CT windows")
        return
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            (args.cuda_mib << 20) / torch.cuda.get_device_properties(0).total_memory
        )
    torch.manual_seed(PLAN["seeds"][0])
    encoder, base = network(args.base, args.device)
    if args.action != "predict":
        result = train(
            encoder,
            base,
            args.device,
            pairs,
            PLAN["seeds"][0],
            PLAN["arms"],
            OUT,
            Path(__file__).with_name("rescue_v3_protocol.json"),
        )
        Path("results/rescue-v3-fit.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
    if args.action != "fit":
        predict(encoder, base, args.device, OUT, PLAN, TEST)
    if args.device == "cuda":
        print(
            "Peak reserved MiB", torch.cuda.max_memory_reserved() // 2**20, flush=True
        )


if __name__ == "__main__":
    main()
