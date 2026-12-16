"""Probe signed CT profiles on the fixed 9B trial, without using the collaborator holdout."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.special import expit

from normals import SHA, TRIAL, attach
from pack import PACK, write_json
from pairs import profile
from score import binary, decision, write_csv
from sources import EXCLUDE, digest, session, volume

OFFSETS = np.arange(-6, 7, dtype="f4")


def ct_profiles(job):
    data, site = job
    url = volume("0009B") + "/0/" + "/".join(map(str, site["index"]))
    response = session().get(url, timeout=(10, 60))
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != site["ct_sha256"]:
        raise ValueError(f"unexpected CT: {site['site']}")
    ct = np.frombuffer(response.content, "u1").reshape(128, 128, 128)
    path = data / site["split"] / "samples" / f"{site['site']}.npz"
    with np.load(path) as f:
        xyz, normal = f["xyz"], f["normal"]
        if xyz.min() < 6 or xyz.max() > 121:
            raise ValueError("a sample would need padding")
        rays = profile(ct, xyz, normal, OFFSETS)
        return site["site"], (rays, f["y"], f["pairs"])


def features(rays):
    x = (rays.astype("f8") - 96) / 40
    n = x.shape[1]
    design = np.empty((len(x), n + n * (n + 1) // 2), "f8")
    design[:, :n] = x
    start = n
    for i in range(n):
        np.multiply(x[:, i : i + 1], x[:, i:], out=design[:, start : start + n - i])
        start += n - i
    return design


def fit(rays, y):
    x = features(rays)
    count = np.bincount(y, minlength=2)
    if count.min() == 0:
        raise ValueError("need both classes")
    weights = 0.5 / count[y]

    def loss(w):
        pred = x @ w[1:] + w[0]
        err = (expit(pred) - y) * weights
        val = weights @ (np.logaddexp(0, pred) - y * pred) + 0.0005 * (w[1:] @ w[1:])
        return val, np.r_[err.sum(), x.T @ err + 0.001 * w[1:]]

    model = minimize(
        loss,
        np.zeros(x.shape[1] + 1),
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 500},
    )
    if not model.success:
        raise RuntimeError(model.message)
    return model.x


def arm_inputs(trial, data, arm, train, blocks):
    path = trial / f"{arm}.parquet"
    if digest(path) != SHA[arm]:
        raise ValueError(f"expected the v0.4 training arm {arm}")
    _, meta = attach(pq.read_table(path), train, data / "train/samples")
    rays = np.empty((len(meta["ink"]), len(OFFSETS)), "f4")
    for j, group in enumerate(meta["scribble_id"]):
        site = group.split(":")[0]
        sl = slice(*meta["offsets"][j : j + 2])
        rays[sl] = blocks[site][0][meta["point_id"][sl]]
    return rays, meta["ink"]


def evaluate(test, beta, name):
    rows, y_all, p_all, mixed = [], [], [], []
    for site, (rays, y, pairs) in test.items():
        x = features(rays)
        pred = x @ beta[1:] + beta[0]
        rev = features(rays[:, ::-1]) @ beta[1:] + beta[0]
        scores = binary(y, pred)
        reverse = binary(y, rev)
        rows.append(
            dict(
                site=site,
                arm=name,
                **scores,
                reverse_auc=reverse["auc"],
                reverse_ap=reverse["ap"],
            )
        )
        y_all.append(y)
        p_all.append(pred)
        pair = pairs[y[pairs].sum(1) == 1]
        indexes = np.where(y[pair[:, 0], None] == 1, pair, pair[:, ::-1])
        mixed.append(pred[indexes])
    pairs = np.concatenate(mixed)
    return rows, {
        "blocks": len(test),
        "pooled": binary(np.concatenate(y_all), np.concatenate(p_all)),
        "macro": {
            k: float(np.mean([r[k] for r in rows]))
            for k in ("ap", "auc", "reverse_ap", "reverse_auc")
        },
        "mixed_sites": sum(len(p) > 0 for p in mixed),
        "mixed": decision(pairs),
    }


def redraw(weights, strata, seed):
    """Redraw both arms; never compare a popular site against a different site."""
    rng = np.random.default_rng(seed)
    soft = rng.integers(4, size=len(weights), dtype="u1") < weights
    uniform = np.zeros(len(weights), bool)
    for ids in strata:
        supported = ids[weights[ids] > 0]
        uniform[rng.choice(supported, int(soft[ids].sum()), replace=False)] = True
    return uniform, soft


def sensitivity(path, blocks, train, test):
    # Exploratory: vary point selection, not the fixed test sites or fit recipe.
    t = pq.read_table(path, columns=["site", "segment", "point_id", "ink", "quarters"])
    t = t.filter(pc.starts_with(t["site"], "0009B_"))
    names, site = np.unique(t["site"].to_numpy(), return_inverse=True)
    if set(names) != set(train):
        raise ValueError("expected only 9B training sites")
    _, segment = np.unique(t["segment"].to_numpy(), return_inverse=True)
    ids = t["point_id"].to_numpy()
    y = t["ink"].to_numpy()
    q = t["quarters"].to_numpy()
    rays = np.empty((len(ids), len(OFFSETS)), "f4")
    for i, key in enumerate(names):
        take = site == i
        rays[take] = blocks[key][0][ids[take]]
        np.testing.assert_array_equal(y[take], blocks[key][1][ids[take]])
    group = np.ravel_multi_index((site, segment, y), (len(names), segment.max() + 1, 2))
    order = np.argsort(group, kind="stable")
    strata = np.split(order, np.flatnonzero(np.diff(group[order])) + 1)
    rows = []
    for seed in range(4161229, 4161237):
        for label, mask in zip(
            ("uniform", "soft"), redraw(q, strata, seed), strict=True
        ):
            beta = fit(rays[mask], y[mask])
            _, report = evaluate(test, beta, label)
            rows.append(
                dict(
                    seed=seed,
                    arm=label,
                    n=int(mask.sum()),
                    ink=int(y[mask].sum()),
                    **report["macro"],
                )
            )
        print("redraw", seed, "delta", rows[-1]["auc"] - rows[-2]["auc"], flush=True)
    write_csv("profile-redraws.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, default=TRIAL)
    parser.add_argument("--data", type=Path, default=PACK)
    parser.add_argument(
        "--redraws",
        type=Path,
        help="optional v0.4 Soft points.parquet for eight exploratory repetitions",
    )
    args = parser.parse_args()
    specs = [
        s
        for s in json.loads((args.data / "provenance.json").read_text())["sites"]
        if s["scroll"] == "0009B"
    ]
    train = {s["site"]: s for s in specs if s["split"] == "train"}
    hold = [s for s in specs if s["split"] == "test"]
    if (len(train), len(hold)) != (80, 17) or any(
        EXCLUDE in r["segments"] for r in specs
    ):
        raise ValueError("not the 9B site split")
    if max(s["index"][0] for s in train.values()) + 1 >= min(
        s["index"][0] for s in hold
    ):
        raise ValueError("missing physical buffer")
    with ThreadPoolExecutor(6) as pool:
        blocks = dict(pool.map(ct_profiles, ((args.data, r) for r in specs)))
    test = {s["site"]: blocks[s["site"]] for s in hold}
    results, by_arm, params = {}, {}, {}
    for arm in ("uniform", "soft"):
        x, y = arm_inputs(args.trial, args.data, arm, train, blocks)
        contrast = x[:, 7:10].mean(1) - x[:, 4:7].mean(1)
        params[arm] = fit(x, y)
        rows, report = evaluate(test, params[arm], arm)
        report.update(
            train_count=len(y),
            train_ink=int(y.sum()),
            mean_jump=float(contrast.mean()),
            fraction_denser=float((contrast > 0).mean()),
        )
        results[arm], by_arm[arm] = report, rows
        print(arm, report, flush=True)
    diff = np.array(
        [
            s["auc"] - u["auc"]
            for s, u in zip(by_arm["soft"], by_arm["uniform"], strict=True)
        ]
    )
    draws = np.random.default_rng(4161228).choice(diff, (10000, len(diff))).mean(1)
    results["primary"] = {
        "soft_minus_uniform_macro_auc": float(diff.mean()),
        "p025_p975": np.quantile(draws, [0.025, 0.975]).tolist(),
        "blocks_positive": int((diff > 0).sum()),
    }
    print(results["primary"])
    write_json(Path("results/profile-probe.json"), results)
    write_json(
        Path("results/profile-models.json"), {k: w.tolist() for k, w in params.items()}
    )
    write_csv("profile-probe.csv", by_arm["uniform"] + by_arm["soft"])
    if args.redraws:
        sensitivity(args.redraws, blocks, train, test)


if __name__ == "__main__":
    main()
