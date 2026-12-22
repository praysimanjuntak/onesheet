"""Compare both contexts and label rules on the same eight full-view footprints."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from bench import score, summarize
from halo import HOME, PLAN, PROTOCOL, pinned

RESULTS = Path("results")
SCORES = HOME / "scores"
ARMS = [f"{size}_{mask}" for size in PLAN["sizes"] for mask in PLAN["masks"]]
MODELS = ["base"] + [f"{a}-{s}" for a in ARMS for s in PLAN["seeds"]]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def decision(rows, views):
    by_seed = {}
    for seed in PLAN["seeds"]:
        chosen = [
            {**row, "model": row["model"].removesuffix(f"-{seed}")}
            for row in rows
            if row["model"] == "base" or row["model"].endswith(f"-{seed}")
        ]
        by_seed[str(seed)] = summarize(chosen, views, ["base", *ARMS])
    all_scores = summarize(rows, views, MODELS)
    means = {}
    for obj, group in all_scores["per_object"].items():
        means[obj] = {"base": group["base"]}
        for arm in ARMS:
            means[obj][arm] = {
                k: float(np.mean([group[f"{arm}-{s}"][k] for s in PLAN["seeds"]]))
                for k in ("ap", "auc", "fpr")
            }
    overall = {
        m: {
            k: float(np.mean([g[m][k] for g in means.values()]))
            for k in ("ap", "auc", "fpr")
        }
        for m in ["base", *ARMS]
    }
    contrasts = {}
    for obj, g in [*means.items(), ("equal_object", overall)]:
        contrasts[obj] = {
            f"{a}_minus_{b}": g[a]["ap"] - g[b]["ap"]
            for a, b in [
                ("384_opposing_fine", "128_opposing_fine"),
                ("384_uncertain", "128_uncertain"),
                ("384_opposing_fine", "384_uncertain"),
                ("128_opposing_fine", "128_uncertain"),
            ]
        }
    failures = []
    for seed, r in by_seed.items():
        rates = r["equal_object"]
        if rates["384_opposing_fine"]["ap"] <= rates["128_opposing_fine"]["ap"]:
            failures.append(f"seed {seed}: no overall AP gain")
    if (
        sum(
            g["384_opposing_fine"]["ap"] > g["128_opposing_fine"]["ap"]
            for g in means.values()
        )
        < 3
    ):
        failures.append("fewer than three objects improved in mean AP")
    losses = []
    for obj, g in means.items():
        full = g["384_opposing_fine"]
        if full["fpr"] > g["128_opposing_fine"]["fpr"] + 0.005:
            failures.append(f"{obj}: context increased FPR by >0.5 pp")
        for other in ("base", "384_uncertain"):
            if full["ap"] <= g[other]["ap"]:
                losses.append(f"{obj}: AP did not exceed {other}")
            if full["fpr"] > g[other]["fpr"] + 0.005:
                losses.append(f"{obj}: FPR up >0.5 pp vs {other}")
    return {
        "per_seed": by_seed,
        "per_object": means,
        "equal_object": overall,
        "mean_ap_deltas": contrasts,
        "context_helpful": not failures,
        "context_failures": failures,
        "recommend": not failures and not losses,
        "baseline_failures": losses,
    }


def collect(sid, path, keep, stock):
    scores = np.empty((len(MODELS), np.count_nonzero(keep)), "u2")
    hashes = []
    for i, key in enumerate(MODELS):
        file = HOME / "maps" / f"{sid}-{key}.npy"
        h = digest(file)
        if key == "base" and h != stock:
            raise ValueError("stock did not replay: " + sid)
        a = np.load(file, mmap_mode="r")
        if a.shape != keep.shape or a.dtype != np.uint16:
            raise ValueError("incorrect map: " + file.name)
        scores[i] = a[keep]
        hashes.append(h)
    np.savez_compressed(path, scores=scores, models=MODELS, hashes=hashes)


def main(rebuild):
    SCORES.mkdir(exist_ok=True, parents=True)
    for k, sha in PLAN["pins"].items():
        if digest(pinned(k)) != sha:
            raise ValueError("changed comparison input: " + k)
    previous = json.loads((RESULTS / "rescue-delta.json").read_text())["views"]
    views, rows, pins = {}, [], {}
    for name, root in [
        ("rescue_v3", Path("data/rescue/reader/test")),
        ("rescue_delta", Path("data/consensus/fresh")),
    ]:
        spec = json.loads(Path(__file__).with_name(name + "_protocol.json").read_text())
        for sid, obj in spec["views"].items():
            views[sid] = obj
            ref = root / (sid + "-labels.npy")
            if digest(ref) != spec["label_sha256"][sid]:
                raise ValueError("wrong reference: " + sid)
            label = np.load(ref, mmap_mode="r")
            keep = label != 0
            truth = label[keep]
            ink = int(np.count_nonzero(truth == 2))
            path = SCORES / (sid + ".npz")
            stock = previous[sid]["map_sha256"]["base"]
            if rebuild:
                collect(sid, path, keep, stock)
            with np.load(path) as d:
                hashes = d["hashes"].tolist()
                if hashes[0] != stock or d["models"].tolist() != MODELS:
                    raise ValueError("wrong baseline or model order")
                pins[sid] = {
                    "scores_sha256": digest(path),
                    "map_sha256": dict(zip(MODELS, hashes, strict=True)),
                }
                for key, s in zip(MODELS, d["scores"], strict=True):
                    rows.append(
                        {
                            "sid": sid,
                            "scroll": obj,
                            "model": key,
                            "support": len(truth),
                            "ink": ink,
                            **score(truth, s),
                        }
                    )
    result = decision(rows, views)
    with (RESULTS / "halo.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (RESULTS / "halo.json").write_text(
        json.dumps(
            {
                "protocol_sha256": digest(PROTOCOL),
                "fit_sha256": digest(RESULTS / "halo-fit.json"),
                **result,
                "sources": pins,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    for key in (
        "equal_object",
        "mean_ap_deltas",
        "context_failures",
        "baseline_failures",
    ):
        print(key, result[key])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--collect", action="store_true")
    main(cli.parse_args().collect)
