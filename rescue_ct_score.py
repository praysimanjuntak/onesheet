"""All supervised validation pixels, equal weight per view within each object."""

import json

import numpy as np
from PIL import Image, ImageDraw
from scipy.special import expit

from duet_panels import target
from pack import write_json
from rescue_targets import ARMS
from rescue_test_data import PLAN, TEST
from score import OUT, write_csv
from v3_score import metrics


def predict_hist(label, scores, rng):
    if scores.shape != (len(ARMS), *label.shape) or not np.isfinite(scores).all():
        raise ValueError("incomplete CT predictions")
    tile, r, c = np.nonzero(label)
    y = label[tile, r, c].astype("i4") - 1
    by_tile, full = [], []
    for p in scores[:, tile, r, c]:
        joint = np.rint(expit(p) * 65535).astype("i4") + y * 65536
        full.append(np.bincount(joint, minlength=2 * 65536).reshape(2, 65536))
        idx = tile * 2048 + (joint >> 6)
        counts = np.bincount(idx, minlength=len(label) * 2048)
        by_tile.append(counts.reshape(len(label), 2, 1024))
    h = np.stack(by_tile, axis=1).reshape(len(label), -1)
    draws = rng.multinomial(len(label), np.full(len(label), 1 / len(label)), size=1000)
    sampled = (draws.astype("f8") @ h).reshape(len(draws), len(ARMS), 2, 1024)
    ok = (sampled[:, 0].sum(-1) > 0).all(1)
    res = np.full((len(draws), len(ARMS)), np.nan)
    res[ok] = metrics(sampled[ok])["ap"]
    return metrics(np.stack(full)), res


def report(rows, draws):
    by_object = {}
    for obj in ("0009B", "0841"):
        main = [r for r in rows if r["scroll"] == obj and r["seed"] == "mean"]
        measures = {
            a: {
                k: float(np.mean([r[k] for r in main if r["arm"] == a]))
                for k in ("ap", "auc", "fpr")
            }
            for a in ARMS
        }
        ap = measures["consensus"]["ap"] - measures["fine"]["ap"]
        fpr = measures["consensus"]["fpr"] - measures["fine"]["fpr"]
        by_object[obj] = {
            "results": measures,
            "delta_ap": ap,
            "delta_fpr": fpr,
            "paired_ap_by_view": draws[obj],
            "passes": ap > 0 and fpr <= 0.01,
        }
    return {
        "objects": by_object,
        "equal_object_ap": {
            a: float(np.mean([o["results"][a]["ap"] for o in by_object.values()]))
            for a in ARMS
        },
        "passes": all(o["passes"] for o in by_object.values()),
    }


def main():
    specs = json.loads((TEST / "sources.json").read_text())
    if [s["scroll"] for s in specs] != ["0009B", "0841", "0841", "0841"] or len(
        {s["sid"] for s in specs}
    ) != 4:
        raise ValueError("missing validation views")
    rng = np.random.default_rng(PLAN["bootstrap_seed"])
    page = Image.new("RGB", (1150, 990), "#10191e")
    draw = ImageDraw.Draw(page)
    draw.text(
        (20, 12),
        "OneSheet Rescue  /  Training a small reader on the CT chips",
        fill="white",
        font_size=27,
    )
    draw.text(
        (20, 54),
        "Most supervised ink in each view. Per arm: mean of two seeds before sigmoid. No pretrained scores at inference.",
        fill="#bfd1dd",
        font_size=17,
    )
    for i, k in enumerate(
        ("Test view", "Reference", "2.399 um only", "Two scans", "Hard sample")
    ):
        draw.text((20 + i * 227, 95), k, fill="#95ded2", font_size=20)
    rows, panels = [], []
    draws = {"0009B": {}, "0841": {}}
    for i, s in enumerate(specs):
        obj, sid = s["scroll"], s["sid"]
        with np.load(TEST / (sid + ".npz")) as f:
            y, origins = f["label"], f["origin_yx"]
        with np.load(TEST / (sid + "-logits.npz")) as f:
            z = np.stack([[f[f"{a}-{seed}"] for a in ARMS] for seed in PLAN["seeds"]])
        avg = z.mean(0, dtype="f8")
        for seed, score in zip([*PLAN["seeds"], "mean"], [*z, avg], strict=True):
            if seed == "mean":
                result, boot = predict_hist(y, avg, rng)
                # PHerc0841 views overlap; the independent sampling unit is not a view.
                delta = boot[:, 1] - boot[:, 0]
                draws[obj][sid] = {
                    "interval": np.nanquantile(delta, [0.025, 0.975]).tolist(),
                    "draws": int(np.isfinite(delta).sum()),
                }
            else:
                lab = y[y > 0].astype("i4") - 1
                levels = np.rint(expit(score[:, y > 0].astype("f8")) * 65535).astype(
                    "i4"
                )
                result = metrics(
                    np.stack(
                        [
                            np.bincount(p + lab * 65536, minlength=131072).reshape(
                                2, 65536
                            )
                            for p in levels
                        ]
                    )
                )
            for j, a in enumerate(ARMS):
                rows.append(
                    {
                        "scroll": obj,
                        "sid": sid,
                        "arm": a,
                        "seed": seed,
                        "n": s["support"],
                        "ink": s["ink"],
                        **{k: float(v[j]) for k, v in result.items()},
                    }
                )
        ix = int((y == 2).sum((1, 2)).argmax())
        top = 131 + 213 * i
        panels.append({"sid": sid, "row_col": origins[ix].tolist()})
        draw.text((20, top + 32), "PHerc" + obj, fill="white", font_size=23)
        draw.text((20, top + 68), sid, fill="#c3d4dd", font_size=17)
        draw.text((20, top + 103), f"{len(y)} tiles", fill="#c3d4dd", font_size=16)
        images = [
            target(y[ix]),
            *[Image.fromarray(np.rint(expit(p[ix]) * 255).astype("u1")) for p in avg],
        ]
        for j, img in enumerate(images):
            page.paste(img.resize((198, 198)), (247 + 227 * j, top))
    write_csv("rescue-ct.csv", rows)
    result = report(rows, draws)
    write_json(OUT / "rescue-ct.json", {**result, "crops": panels})
    page.save(OUT / "rescue-ct.png")
    print(result)


if __name__ == "__main__":
    main()
