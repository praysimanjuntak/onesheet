"""External surface-conditioned evaluation. Neither class enters the point scorer."""

import json

import numpy as np
import pyarrow.parquet as pq

from depth_data import PROFILES, select_shift
from depth_external import DEST
from duet import PACK, SCROLLS
from duet_score import bootstrap, evaluate
from pack import write_json
from pairs import entry_offsets
from profile_probe import features
from score import OUT, write_csv
from sources import digest

LABELS = {
    "0841": "c605fb9bd68918aefbf27e06aafb6ab67aee34e3d5a321e8f2a34eaefea7f607",
    "1447": "553696416faa16c34a59a663938b66de548e644842eceaf426b2a06ac5809507",
}


def orientation(rays, segments):
    jumps = rays[:, 20:27:2].mean(1) - rays[:, 10:17:2].mean(1)
    means = np.bincount(segments, weights=jumps) / np.bincount(segments) / 256
    return np.where(means[segments] < 0, -1, 1), means


def score_points(rays, sign, step, models):
    if rays.shape != (len(sign), 37) or abs(step) > 4:
        raise ValueError("incomplete native support")
    scores = {}
    for i in range(0, len(rays), 32768):
        sl = slice(i, i + 32768)
        v = rays[sl].astype("f4") / 256
        flip = sign[sl] < 0
        v[flip] = v[flip, ::-1]
        delta, _, _ = entry_offsets(v[:, 6:31:2])
        base = 18 + (2 * delta).astype(int)
        for name, offset in (("entry", 0), ("depth", step)):
            indices = base[:, None] + offset + np.arange(-6, 7, 2)
            x = features(np.take_along_axis(v, indices, axis=1))
            for fit, b in models.items():
                key = fit + "@" + name
                if key not in scores:
                    scores[key] = np.empty(len(rays))
                scores[key][sl] = x @ b[1:] + b[0]
    return {k: p.reshape(-1, 2) for k, p in scores.items()}


def predict(obj, models, step):
    with np.load(DEST / (obj + ".npz")) as f:
        rays = f["rays"].reshape(-1, 37)
    path = PACK / (obj + ".parquet")
    if digest(path) != LABELS[obj]:
        raise ValueError("expected v0.4 Duet row order")
    t = pq.read_table(path, columns=["a_segment", "b_segment"])
    names = np.column_stack([t[k].to_numpy() for k in t.column_names]).ravel()
    segments, ids = np.unique(names, return_inverse=True)
    sign, mean = orientation(rays, ids)
    scores = score_points(rays, sign, step, models)
    return scores, dict(zip(segments.tolist(), mean.tolist(), strict=True))


def summarize(obj, scores, rows):
    t = pq.read_table(PACK / (obj + ".parquet"))
    results, draws = {}, {}
    for key, p in scores.items():
        for r in evaluate(t, p):
            rows.append(dict(scroll=obj, fit_center=key, **r))
            if r["target"] == 0.8 and r["stratum"] == "all":
                results[key] = {
                    k: r[k]
                    for k in (
                        "coverage",
                        "achieved",
                        "neighbor_error",
                        "both_recovered",
                        "blank_pair_error",
                        "order",
                        "ap",
                    )
                }
        if key in ("entry@entry", "depth@depth"):
            draws[key] = bootstrap(t, p, 51217)
    a, b = results["entry@entry"], results["depth@depth"]
    cmp = {}
    for k in ("neighbor_error", "both_recovered"):
        delta = draws["depth@depth"][k] - draws["entry@entry"][k]
        cmp[k] = {
            "delta": b[k] - a[k],
            "p025_p975": np.nanquantile(delta, [0.025, 0.975]).tolist(),
            "draws": int(np.isfinite(delta).sum()),
        }
    return {
        "scores": results,
        "comparison": cmp,
        "passes": b["neighbor_error"] < a["neighbor_error"]
        and b["both_recovered"] >= a["both_recovered"],
    }


def main():
    models = {
        k: np.asarray(v)
        for k, v in json.loads((OUT / "depth-models.json").read_text()).items()
    }
    calibration = json.loads((PROFILES / "calibration.json").read_text())
    step = select_shift(
        np.mean([r["contrast"] for r in calibration if r["excluded_z"] is None], axis=0)
    )
    result, rows = {}, []
    for obj in SCROLLS:
        scores, signs = predict(obj, models, step)
        result[obj] = dict(material_contrast=signs, **summarize(obj, scores, rows))
        print(
            obj, "shift", step / 2, "comparison", result[obj]["comparison"], flush=True
        )
    write_json(
        OUT / "depth-duet.json",
        {
            "shift": step / 2,
            "objects": result,
            "passes": all(r["passes"] for r in result.values()),
        },
    )
    write_csv("depth-duet.csv", rows)


if __name__ == "__main__":
    main()
