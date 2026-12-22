"""Apply the paired decoder difference to frozen V3. No optimizer or data-dependent scaling."""

import argparse
import json
from pathlib import Path

import torch

from rescue_context import PLAN, RUN, TEST
from rescue_v3 import OUT, verify_test
from sources import digest
from v3_reader import PLAN as V3
from v3_reader import network, predict

PROTOCOL = json.loads(
    Path(__file__).with_name("rescue_delta_protocol.json").read_text()
)
FRESH = Path("data/consensus/fresh")
DEST = RUN / "delta" / "adapters"


def difference(stock, treated, control):
    if stock.keys() != treated.keys() or stock.keys() != control.keys():
        raise ValueError("decoder keys differ")
    out = {}
    for key, b in stock.items():
        f, u = treated[key], control[key]
        if any(p.shape != b.shape or p.dtype != b.dtype for p in (f, u)):
            raise ValueError(f"incompatible tensors for {key}")
        if b.dtype == torch.float32:
            out[key] = b + (f - u)
            if not torch.isfinite(out[key]).all():
                raise ValueError(f"nonfinite tensor for {key}")
        elif not b.is_floating_point() and torch.equal(f, b) and torch.equal(u, b):
            out[key] = b
        else:
            raise ValueError(f"unexpected buffer for {key}")
    return out


def build(base):
    seed = PLAN["seeds"][0]
    inputs = {}
    DEST.mkdir(parents=True, exist_ok=True)
    for name, sha in PROTOCOL["adapters"].items():
        path = OUT / name
        if digest(path) != sha:
            raise ValueError("must use the original frozen pair")
        ck = torch.load(path, weights_only=True, map_location="cpu")
        arm = ck["arm"]
        if (
            ck["base"] != V3["sha256"]
            or ck["seed"] != seed
            or name != f"{arm}-{seed}.pt"
        ):
            raise ValueError("wrong adapter provenance")
        inputs[arm] = ck["decoder"]
        copy = DEST / name
        if not copy.exists():
            copy.hardlink_to(path)
        if digest(copy) != sha:
            raise ValueError("changed adapter in prediction directory")
    state = difference(base.state_dict(), inputs["opposing_fine"], inputs["uncertain"])
    path = DEST / f"delta-{seed}.pt"
    torch.save(
        {
            "base": V3["sha256"],
            "arm": "delta",
            "seed": seed,
            "steps": 0,
            "sources": PROTOCOL["adapters"],
            "decoder": state,
        },
        path,
    )
    print("Delta adapter", len(state), "tensors", digest(path), flush=True)


def verify_inputs():
    verify_test()
    cases = json.loads((FRESH / "cases.json").read_text())
    if {r["sid"]: r["scroll"] for r in cases} != PROTOCOL["views"] or len(cases) != len(
        PROTOCOL["views"]
    ):
        raise ValueError("wrong transfer objects")
    for sid in PROTOCOL["views"]:
        for key, ext in [("ct_sha256", ".npy"), ("label_sha256", "-labels.npy")]:
            if digest(FRESH / (sid + ext)) != PROTOCOL[key][sid]:
                raise ValueError(f"{sid}{ext} does not match the frozen inputs")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["build", "predict"])
    cli.add_argument("--base", type=Path, default=Path("data/v3/base.pth"))
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = cli.parse_args()
    if args.action == "build":
        _, base = network(args.base, "cpu")
        build(base)
        return
    verify_inputs()
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            (6144 << 20) / torch.cuda.get_device_properties(0).total_memory
        )
    encoder, base = network(args.base, args.device)
    plan = {**PLAN, "arms": [*PLAN["arms"], "delta"]}
    for folder in (TEST, FRESH):
        predict(encoder, base, args.device, DEST, plan, folder)
    if args.device == "cuda":
        print("Peak reserved MiB", torch.cuda.max_memory_reserved() // 2**20)


if __name__ == "__main__":
    main()
