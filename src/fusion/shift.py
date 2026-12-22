"""OneSheet Shift. Refit portable Argus V3 heads without loading a scan or PyTorch."""

import argparse
import json
from pathlib import Path

import numpy as np

from bench_precision import verify

PLAN = json.loads(Path(__file__).with_name("shift_protocol.json").read_text())
HOME = Path("data/shift")
HEADS = HOME / "heads.npz"
KEYS = [f"{a}-{seed}" for seed in PLAN["seeds"] for a in PLAN["methods"]]


def moments(features, masks, base):
    """The same design matrix anchors both arms. Ignored pixels have zero residual."""
    n = features.shape[1] * features.shape[2]
    x = np.empty((n, len(base)), dtype="f8")
    x[:, :-1] = features.reshape(len(base) - 1, n).T
    x[:, -1] = 1
    stock = x @ base
    m = masks.reshape(2, n)
    target = np.where(m == 2, np.log(3.0), -np.log(3.0))
    r = np.where(m == 0, 0.0, target - stock)
    return x.T @ x / n, r @ x / n


def fit(gram, rhs, base, ridge):
    a = gram.mean(0)
    a.flat[:: len(base) + 1] += ridge
    update = np.linalg.solve(a, rhs.mean(0).T).T
    if not np.isfinite(update).all():
        raise ValueError("invalid fitted coefficients")
    return (base + np.vstack([update, update[1] - update[0]])).astype("f4")


def refit():
    heads = {}
    for seed in PLAN["seeds"]:
        with np.load(HOME / f"moments-{seed}.npz", allow_pickle=False) as data:
            if data["checkpoint"].item() != PLAN["argus"] or len(data["sid"]) != 341:
                raise ValueError("unexpected statistics source")
            params = fit(data["gram"], data["rhs"], data["base"], PLAN["ridge"])
        for method, coeff in zip(PLAN["methods"], params, strict=True):
            heads[f"{method}-{seed}"] = coeff
    np.savez(HEADS, **heads)
    return heads


def merge(ckpt, head, dest):
    import torch

    verify(ckpt, PLAN["argus"])
    with np.load(HEADS, allow_pickle=False) as f:
        w = f[head]
    if w.shape != (33,) or w.dtype != np.float32 or not np.isfinite(w).all():
        raise ValueError("invalid Argus head")
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    layer = "network.task_heads.ink."
    ck["model"][layer + "weight"] = torch.from_numpy(w[:-1].reshape(1, 32, 1, 1))
    ck["model"][layer + "bias"] = torch.from_numpy(w[-1:])
    ck["onesheet"] = {"head": head, "base": PLAN["argus"]}
    with dest.open("xb") as f:
        torch.save(ck, f)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cmd = cli.add_subparsers(dest="mode", required=True)
    cmd.add_parser("fit")
    m = cmd.add_parser("merge")
    m.add_argument("base", type=Path)
    m.add_argument("head", choices=KEYS)
    m.add_argument("out", type=Path)
    args = cli.parse_args()
    if args.mode == "fit":
        for k, v in refit().items():
            print(k, v.shape)
    else:
        merge(args.base, args.head, args.out)
