"""Fit five positive-weight readers with a NumPy solve, or apply their convex mixture."""

import argparse
import json
from pathlib import Path

import numpy as np

PLAN = json.loads(Path(__file__).with_name("fusion_protocol.json").read_text())
READERS = PLAN["readers"]
ROOT = Path("data/fusion")
WEIGHTS = Path("results/fusion-weights.json")


def pair_moments(values, label):
    """Exact moments of all ink-minus-blank pairs without materializing a product."""
    p, n = [values[:, label == c].astype("f8") for c in (2, 1)]
    if not p.size or not n.size:
        raise ValueError("need both labeled classes within a center")
    a, b = p.mean(1), n.mean(1)
    cross = np.outer(a, b)
    return p @ p.T / p.shape[1] + n @ n.T / n.shape[1] - cross - cross.T, a - b


def solve(gram, rhs):
    # Only 31 nonempty supports. The optimum on a boundary is an interior optimum on a smaller support.
    size = len(rhs)
    a = gram + np.eye(size) * PLAN["ridge"]
    best = 0.0
    w = np.zeros(size)
    for bits in range(1, 1 << size):
        idx = [i for i in range(size) if bits & (1 << i)]
        x = np.linalg.solve(a[np.ix_(idx, idx)], rhs[idx])
        if (x > 0).all() and (gain := float(x @ rhs[idx])) > best:
            w.fill(0.0)
            w[idx] = x
            best = gain
    if best == 0.0:
        raise ValueError("no positively oriented signal")
    return w / w.sum()


def fit():
    with np.load(ROOT / "train.npz", allow_pickle=False) as d:
        if d["readers"].tolist() != READERS or len(d["sid"]) != 341:
            raise ValueError("wrong training population or channel order")
        prob = d["prob"]
        if prob.shape != (341, len(READERS), 128, 128) or not (
            0 <= prob.min() and prob.max() <= 1
        ):
            raise ValueError("expected native center probabilities")
        masks = [d["single"], d["dual"]]
        if any(
            m.dtype != np.uint8 or m.shape != (341, 128, 128) or m.max() > 2
            for m in masks
        ):
            raise ValueError("invalid mask encoding or coverage")
        for c in (1, 2):
            counts = [(m == c).sum((1, 2)) for m in masks]
            if not np.array_equal(*counts) or counts[0].min() == 0:
                raise ValueError("unmatched class budgets")
        result = {
            "readers": READERS,
            "ink": int((masks[1] == 2).sum()),
            "blank": int((masks[1] == 1).sum()),
        }
        stats = {}
        for arm, m in zip(("single", "dual"), masks, strict=True):
            gram, rhs = map(
                np.stack,
                zip(
                    *(pair_moments(x, y) for x, y in zip(prob, m, strict=True)),
                    strict=True,
                ),
            )
            stats[arm + "_gram"] = gram
            stats[arm + "_rhs"] = rhs
            result[arm] = solve(gram.mean(0), rhs.mean(0)).tolist()
        np.savez_compressed(
            ROOT / "moments.npz",
            readers=READERS,
            sid=d["sid"],
            origin_yx=d["origin_yx"],
            **stats,
        )
    WEIGHTS.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result)


def mix(planes, weights):
    if (
        len(weights) != len(READERS)
        or not np.isclose(sum(weights), 1.0)
        or min(weights) < 0
    ):
        raise ValueError("expected one convex weight per reader")
    out = None
    for p, w in zip(planes, weights, strict=True):
        if p.dtype.kind != "f" or not (p.min() >= 0 and p.max() <= 1):
            raise ValueError("expected finite probabilities in [0,1]")
        if out is None:
            out = np.zeros_like(p, dtype="f8")
        if p.shape != out.shape:
            raise ValueError("unaligned input maps")
        if w:
            out += np.multiply(p, w, dtype="f8")
    return np.clip(out, 0.0, 1.0, out=out).astype("f4")


def load_map(path):
    data = np.load(path, mmap_mode="r")
    if data.ndim != 2:
        raise ValueError("expected two-dimensional ink maps")
    if data.dtype == np.uint16:
        return data.astype("f4") / 65535
    return data


def apply(folder, dest, arm):
    config = json.loads(WEIGHTS.read_text())
    if config["readers"] != READERS:
        raise ValueError("wrong reader order")
    planes = (load_map(folder / (m + ".npy")) for m in READERS)
    values = mix(planes, config[arm])
    with dest.open("xb") as f:
        np.save(f, values)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cmd = cli.add_subparsers(dest="action", required=True)
    cmd.add_parser("fit")
    run = cmd.add_parser("apply")
    run.add_argument("folder", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--arm", choices=["single", "dual"], default="dual")
    args = cli.parse_args()
    if args.action == "fit":
        fit()
    else:
        apply(args.folder, args.output, args.arm)
