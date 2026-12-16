"""Train from the two small profile files; optionally measure eight-view transfer."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from depth_data import CENTER, PROFILES, blocks, load_profiles, strata
from pack import write_json
from profile_probe import features, fit
from score import OUT, binary, decision, write_csv
from sources import ROOT, TRAIN, digest
from v3_score import metrics

ARMS = ("entry", "depth")


def train_models(data):
    rng = np.random.default_rng(50516)
    examples, shift = [], []
    for _, sl, d2 in blocks(data):
        for c in (0, 1):
            candidates = (
                np.flatnonzero(data["matched"][sl] & (data["ink"][sl] == c)) + sl.start
            )
            if len(candidates) > 192:
                candidates = rng.choice(candidates, 192, replace=False)
            examples.append(candidates)
            shift.append(np.full(len(candidates), d2, "i4"))
    index = np.concatenate(examples)
    y = data["ink"][index]
    positions = CENTER + np.arange(-6, 7, 2)
    entry = data["rays"][index[:, None], positions]
    depth = data["rays"][index[:, None], positions + np.concatenate(shift)[:, None]]
    return {
        name: fit(rays / 256, y)
        for name, rays in zip(ARMS, (entry, depth), strict=True)
    }, {"n": len(y), "ink": int(y.sum())}


def placement(site, data, sl, d2):
    rays, y, seg = (data[k][sl] for k in ("rays", "ink", "segment"))
    mesh = rays[np.arange(len(y)), CENTER + data["mesh_delta2"][sl]]
    scores = {"mesh": mesh, "entry": rays[:, CENTER], "depth": rays[:, CENTER + d2]}
    parts = list(strata(seg, y, np.ones(len(y), bool)))
    if not parts:
        return None
    cols = {}
    for k, v in scores.items():
        cols[k + "_auc"] = float(
            np.mean([binary(y[p | n], v[p | n])["auc"] for p, n in parts])
        )
        cols[k + "_contrast"] = float(
            np.mean([v[p].mean() - v[n].mean() for p, n in parts]) / 256
        )
        cols[k + "_material"] = float(np.mean(v >= 84 * 256))
    return dict(
        site=site,
        scroll=site.split("_")[0],
        segments=len(parts),
        n=sum(int((p | n).sum()) for p, n in parts),
        delta_voxels=d2 / 2,
        **cols,
    )


def primary_summary(rows):
    rng = np.random.default_rng(51216)
    keys = [k for k in rows[0] if k.endswith(("_auc", "_contrast", "_material"))]
    obj_results, draws = {}, []
    for obj in TRAIN:
        selected = [r for r in rows if r["scroll"] == obj]
        delta = np.array([r["depth_auc"] - r["entry_auc"] for r in selected])
        draws.append(rng.choice(delta, (10000, len(delta))).mean(1))
        obj_results[obj] = dict(
            blocks=len(selected),
            segments=sum(r["segments"] for r in selected),
            n=sum(r["n"] for r in selected),
            delta_voxels=selected[0]["delta_voxels"],
            gain=float(delta.mean()),
            **{k: float(np.mean([r[k] for r in selected])) for k in keys},
        )
    macro = {
        k: float(np.mean([v[k] for v in obj_results.values()])) for k in (*keys, "gain")
    }
    ci = np.quantile(np.mean(draws, axis=0), [0.025, 0.975]).tolist()
    return {
        "by_object": obj_results,
        "macro": macro,
        "paired_p025_p975": ci,
        "passes": ci[0] > 0 and min(r["gain"] for r in obj_results.values()) >= -0.01,
    }


def mixed_scores(data, logits):
    y, ij = data["ink"], data["pairs"]
    mixed = ij[y[ij].sum(1) == 1]
    ordered = np.where(y[mixed[:, 0], None] == 1, mixed, mixed[:, ::-1])
    both = ij[y[ij].sum(1) == 2]
    scores = decision(logits[ordered])
    scores.update(
        both_n=len(both),
        both_found=int(np.all(logits[both] >= scores["threshold"], axis=1).sum()),
    )
    return scores


def evaluate(data, models):
    loc = []
    site_scores = []
    results = {}
    for site, sl, d2 in blocks(data):
        row = placement(site, data, sl, d2)
        if row is not None:
            loc.append(row)
    for arm, beta in models.items():
        logits = np.empty(len(data["ink"]))
        for site, sl, d2 in blocks(data):
            c = CENTER + (d2 if arm == "depth" else 0)
            x = data["rays"][sl, c - 6 : c + 7 : 2] / 256
            logits[sl] = features(x) @ beta[1:] + beta[0]
            site_scores.append(
                dict(
                    arm=arm,
                    site=site,
                    scroll=site.split("_")[0],
                    **binary(data["ink"][sl], logits[sl]),
                )
            )
        obj = {
            s: {
                k: float(
                    np.mean(
                        [
                            r[k]
                            for r in site_scores
                            if r["arm"] == arm and r["scroll"] == s
                        ]
                    )
                )
                for k in ("ap", "auc")
            }
            for s in TRAIN
        }
        macro = {k: float(np.mean([z[k] for z in obj.values()])) for k in ("ap", "auc")}
        results[arm] = {
            "by_object": obj,
            "macro": macro,
            "mixed": mixed_scores(data, logits),
        }
    write_csv("depth-placement.csv", loc)
    write_csv("depth-reader.csv", site_scores)
    return {"placement": primary_summary(loc), "reader": results}


def score_view(stack, labels, models):
    """A common, fixed center and direction for the two fits in each comparison."""
    if stack.shape != (17, *labels.shape):
        raise ValueError("wrong external input dimensions")
    hist = np.zeros((len(models), 2 * 65536), "i8")
    for i in range(0, len(labels), 32):
        sl = slice(i, i + 32)
        valid = labels[sl] != 0
        if not valid.any():
            continue
        y = (labels[sl][valid].astype("i4") - 1) * 65536
        rays = stack[14:1:-1, sl][:, valid].T
        for j, x in ((0, rays[:, 3:10]), (2, rays)):
            design = features(x)
            for k, b in enumerate(list(models.values())[j : j + 2], start=j):
                levels = np.rint(expit(design @ b[1:] + b[0]) * 65535).astype("i4")
                hist[k] += np.bincount(y + levels, minlength=131072)
    return metrics(hist.reshape(-1, 2, 65536))


def transfer(models):
    old = json.loads((OUT / "profile-models.json").read_text())
    all_models = {
        **models,
        **{"9b_" + k: np.asarray(old[k]) for k in ("uniform", "soft")},
    }
    rows = []
    for folder in (ROOT / "v3/test", ROOT / "consensus/fresh"):
        checksums = {}
        for line in (folder / "SHA256SUMS").read_text().splitlines():
            sha, name = line.split("  ", 1)
            checksums[name] = sha
        for r in json.loads((folder / "cases.json").read_text()):
            if r["scroll"] == "0343P":
                continue
            paths = [folder / (r["sid"] + suffix) for suffix in (".npy", "-labels.npy")]
            for path in paths:
                if digest(path) != checksums[path.name]:
                    raise ValueError(path)
            stack, labels = (np.load(p, mmap_mode="r") for p in paths)
            if np.count_nonzero(labels) != r["n"] or np.sum(labels == 2) != r["ink"]:
                raise ValueError("changed reference support")
            values = score_view(stack, labels, all_models)
            for j, arm in enumerate(all_models):
                rows.append(
                    dict(
                        scroll=r["scroll"],
                        sid=r["sid"],
                        arm=arm,
                        n=r["n"],
                        ink=r["ink"],
                        **{k: float(v[j]) for k, v in values.items()},
                    )
                )
    write_csv("depth-transfer.csv", rows)
    keys = ("ap", "auc", "fpr")
    groups = {}
    for obj in sorted({r["scroll"] for r in rows}):
        groups[obj] = {
            arm: {
                k: float(
                    np.mean(
                        [r[k] for r in rows if r["scroll"] == obj and r["arm"] == arm]
                    )
                )
                for k in keys
            }
            for arm in all_models
        }
    if len(groups) != 4 or len(rows) != 8 * len(all_models):
        raise ValueError("expected eight views from four objects")
    macro = {
        arm: {k: float(np.mean([v[arm][k] for v in groups.values()])) for k in keys}
        for arm in all_models
    }
    result = {
        "by_object": groups,
        "macro": macro,
        "n": sum(r["n"] for r in rows if r["arm"] == "entry"),
        "passes": all(v["depth"]["ap"] > v["entry"]["ap"] for v in groups.values()),
    }
    print("Reference transfer", result, flush=True)
    write_json(OUT / "depth-transfer.json", result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profiles", type=Path, default=PROFILES)
    p.add_argument("--transfer", action="store_true")
    args = p.parse_args()
    models, n = train_models(load_profiles("train", args.profiles))
    result = evaluate(load_profiles("test", args.profiles), models)
    result["training"] = n
    print(result, flush=True)
    write_json(OUT / "depth-score.json", result)
    write_json(OUT / "depth-models.json", {k: v.tolist() for k, v in models.items()})
    if args.transfer:
        transfer(models)


if __name__ == "__main__":
    main()
