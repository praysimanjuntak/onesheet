"""Run the frozen Halo comparison. No training on, or selection by, test labels."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from halo import HOME, MANIFEST, PLAN, PROTOCOL, load, pinned, window
from rescue_context import TEST
from rescue_delta import FRESH, verify_inputs
from rescue_v3 import train, validate_pair
from sources import digest
from v3_reader import network, predict

OUT = HOME / "adapters"


def training():
    if json.loads(MANIFEST.read_text())["protocol_sha256"] != digest(PROTOCOL):
        raise ValueError("unrecognized Halo manifest")
    short, full = [], []
    for sid, n in PLAN["centers"].items():
        d = load(sid)
        centers = d["ct"][d["tiles"][:, 1, 1]]
        targets = np.stack([d[k] for k in PLAN["masks"]], axis=1)
        if len(targets) != n or centers.shape[0] != n:
            raise ValueError("wrong training population")
        validate_pair(centers, targets)
        for i, mask in enumerate(targets):
            ct = window(d, i)
            np.testing.assert_array_equal(ct[:, 128:256, 128:256], centers[i])
            short.append((centers[i], mask))
            full.append((ct, mask))
    return {128: short, 384: full}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["check", "run", "predict"])
    cli.add_argument("--base", type=Path, default=Path("data/v3/base.pth"))
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = cli.parse_args()
    for file, sha in PLAN["pins"].items():
        if digest(pinned(file)) != sha:
            raise ValueError("changed input: " + file)
    verify_inputs()
    if args.action != "predict":
        crops = training()
        print(
            "Matched training centers",
            len(crops[384]),
            "and eight test grids verified",
            flush=True,
        )
    if args.action == "check":
        return
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            (6144 << 20) / torch.cuda.get_device_properties(0).total_memory
        )
    arms = {size: [f"{size}_{a}" for a in PLAN["masks"]] for size in PLAN["sizes"]}
    encoder, base = network(args.base, args.device)
    fit = Path("results/halo-fit.json")
    if args.action == "run":
        results = []
        for seed in PLAN["seeds"]:
            for size, names in arms.items():
                print("Paired fit", seed, size, flush=True)
                torch.manual_seed(seed)
                run = train(
                    encoder, base, args.device, crops[size], seed, names, OUT, PROTOCOL
                )
                results.append(run)
            if results[-1]["schedule_sha256"] != results[-2]["schedule_sha256"]:
                raise ValueError("unmatched training schedule")
        fit.write_text(
            json.dumps(
                {"data_sha256": digest(MANIFEST), "runs": results},
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
    report = json.loads(fit.read_text())
    plan = {
        "arms": [name for names in arms.values() for name in names],
        "seeds": PLAN["seeds"],
    }
    expected = {f"{arm}-{s}.pt" for arm in plan["arms"] for s in plan["seeds"]}
    for run in report["runs"]:
        if run["protocol_sha256"] != digest(PROTOCOL):
            raise ValueError("different training protocol")
        for name, sha in run["adapters"].items():
            if name not in expected or digest(OUT / name) != sha:
                raise ValueError("wrong decoder: " + name)
            expected.remove(name)
    if expected:
        raise ValueError("missing comparison arms")
    for folder in (TEST, FRESH):
        predict(encoder, base, args.device, OUT, plan, folder)
    if args.device == "cuda":
        print(
            "Peak reserved MiB", torch.cuda.max_memory_reserved() // 2**20, flush=True
        )


if __name__ == "__main__":
    main()
