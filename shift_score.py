"""Replay all 56 held-out Argus maps with NumPy. No fitting from evaluation data."""

import argparse
import json

import numpy as np

from bench import score, summarize
from bench_precision import verify
from field import RESULTS, cases, reference
from field_score import save
from shift import HEADS, HOME, KEYS, PLAN


def decide(rows, views):
    by_seed = {}
    for seed in PLAN["seeds"]:
        selected = [
            {**r, "model": r["model"].removesuffix(f"-{seed}")}
            for r in rows
            if r["model"] == "stock" or r["model"].endswith(f"-{seed}")
        ]
        by_seed[str(seed)] = summarize(selected, views, ["stock", *PLAN["methods"]])
    stats = summarize(rows, views, ["stock", *KEYS])
    means = {}
    for obj, rates in stats["per_object"].items():
        means[obj] = {"stock": rates["stock"]}
        for m in PLAN["methods"]:
            means[obj][m] = {
                k: float(np.mean([rates[f"{m}-{s}"][k] for s in PLAN["seeds"]]))
                for k in ("ap", "auc", "fpr")
            }
    failures = []
    primary = {}
    for seed, g in by_seed.items():
        delta = float(
            np.mean(
                [
                    g["per_object"][o]["difference"]["ap"]
                    - g["per_object"][o]["stock"]["ap"]
                    for o in PLAN["primary"]
                ]
            )
        )
        primary[seed] = delta
        if delta <= 0:
            failures.append(f"seed {seed}: no AP gain on primary objects")
    for obj, g in means.items():
        d = g["difference"]
        if d["fpr"] > g["stock"]["fpr"] + 0.005:
            failures.append(f"{obj}: FPR increased by more than 0.5 pp")
        if obj in PLAN["primary"]:
            for ctrl in ("stock", "uncertain"):
                if d["ap"] <= g[ctrl]["ap"]:
                    failures.append(f"{obj}: AP did not exceed {ctrl}")
        elif d["ap"] < g["stock"]["ap"] - 0.005:
            failures.append(f"{obj}: AP loss exceeded 0.005")
    return {
        "recommend": not failures,
        "failures": failures,
        "primary_ap_delta": primary,
        "mean": means,
        "per_seed": by_seed,
    }


def collect(c, mask, dest):
    sid = c["sid"]
    arrays = []
    for key in ["stock", *KEYS]:
        path = HOME / "maps" / f"{sid}-{key}.npy"
        if key == "stock":
            verify(path, c["argus_sha256"])
        image = np.load(path, mmap_mode="r")
        if image.shape != mask.shape or image.dtype != np.uint16:
            raise ValueError("wrong map: " + str(path))
        arrays.append(image[mask])
    np.savez_compressed(dest, models=["stock", *KEYS], scores=np.stack(arrays))


def main(rebuild):
    fit = json.loads((RESULTS / "shift-fit.json").read_text())
    verify(HEADS, fit["heads"])
    folder = HOME / "scores"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    views = {}
    for c, _ in cases():
        sid = c["sid"]
        views[sid] = c["scroll"]
        if fit["stock"][sid] != c["argus_sha256"]:
            raise ValueError("stock inference mismatch: " + sid)
        y = reference(c)
        mask = y != 0
        truth = y[mask]
        path = folder / (sid + ".npz")
        if rebuild:
            collect(c, mask, path)
        with np.load(path) as z:
            if z["models"].tolist() != ["stock", *KEYS]:
                raise ValueError("incomplete comparison")
            for key, pred in zip(z["models"].tolist(), z["scores"], strict=True):
                rows.append(
                    {
                        "sid": sid,
                        "scroll": views[sid],
                        "model": key,
                        "support": len(truth),
                        "ink": c["ink"],
                        **score(truth, pred),
                    }
                )
    report = decide(rows, views)
    save("shift", rows, report)
    print(report["failures"], report["primary_ap_delta"], report["mean"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--collect", action="store_true")
    main(cli.parse_args().collect)
