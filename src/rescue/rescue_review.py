"""How many real V4 mistakes can a reader conflict recover at fixed review cost?"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from duet_panels import target
from pack import write_json
from rescue_data import CACHE, SCORES, channel, crop, fine_labels
from rescue_sources import sources
from rescue_test_data import TEST
from score import OUT, write_csv
from sources import digest, session

PLAN = json.loads(Path(__file__).with_name("rescue_review_protocol.json").read_text())
SID = PLAN["sid"]
REPLICATION = json.loads(
    Path(__file__).with_name("rescue_replication_protocol.json").read_text()
)["views"]
SOURCE = TEST / "review.json"
METHODS = ("flag", "uniform", "uncertain", "opposing_fine", "other_native", "distance")


def prepare(spec):
    sid = spec["sid"]
    names = (*SCORES, "fine")
    response = session().get(spec["source"] + "/0/.zarray", timeout=30)
    response.raise_for_status()
    sources(spec["scroll"], spec["segment"], response.json()["shape"][1:], names)
    root = CACHE / sid
    info = {k: json.loads((root / (k + ".json")).read_text()) for k in names}
    if sid == SID:
        record = next(
            r
            for r in json.loads((OUT / "selection.json").read_text())
            if r["object"] == PLAN["object"]
        )
        if info["fine"]["sha256"] != record["source_sha256"]:
            raise ValueError("changed 9B fine scan")
    with np.load(TEST / (sid + ".npz")) as f:
        pos = f["origin_yx"]
    maps = {k: crop(channel(root, k, info[k]), pos) for k in names}
    path = TEST / (sid + "-review.npz")
    np.savez_compressed(path, origin_yx=pos, **maps)
    return {"segment": spec["segment"], "maps": info, "sha256": digest(path)}


def review(scores, support):
    """Only reader calls, scores and annotated support enter the review queues."""
    reader, argus, v4, fine = scores.astype("i4")
    valid = support & (scores > 0).all(axis=0)
    call = v4 >= 128
    mask = (
        valid
        & ((reader >= 128) == call)
        & ((argus >= 128) == call)
        & (fine_labels(fine) == 2 - call.astype("i4"))
    )
    for ink in (False, True):
        candidates = np.flatnonzero(valid & (call == ink))
        ids = np.flatnonzero(mask & (call == ink))
        orders = (
            np.abs(2 * v4 - 255),
            fine if ink else -fine,
            (reader + argus) * (1 if ink else -1),
            -np.abs(v4 - fine),
        )
        ranked = [
            candidates[np.argsort(x.ravel()[candidates], kind="stable")[: len(ids)]]
            for x in orders
        ]
        yield ink, candidates, ids, ranked


def summarize(rows, rng):
    cells = np.array(
        [[r[k] for k in ("support", "errors", "budget", *METHODS)] for r in rows]
    )
    totals = cells.sum(axis=0)
    support, errors, budget, found = totals[:4]
    weights = rng.multinomial(len(rows), np.full(len(rows), 1 / len(rows)), size=2000)
    sampled = weights @ cells
    sampled = sampled[sampled[:, 2] > 0]
    return {
        "support": int(support),
        "errors": int(errors),
        "budget": int(budget),
        "tiles_with_flags": int((cells[:, 2] > 0).sum()),
        "recall": found / errors if errors else None,
        "methods": {
            k: {
                "found": totals[j],
                "precision": totals[j] / budget if budget else None,
                "fraction_of_errors": totals[j] / errors if errors else None,
                **{
                    source + "_minus_method_interval": np.quantile(
                        (sampled[:, 3 + METHODS.index(source)] - sampled[:, j])
                        / sampled[:, 2],
                        [0.025, 0.975],
                    ).tolist()
                    if budget
                    else None
                    for source in ("flag", "opposing_fine")
                },
            }
            for j, k in enumerate(METHODS, 3)
        },
    }


def panels(spec, label, maps, picks, pos, totals):
    page = Image.new("RGB", (1445, 660), "#10191e")
    text = ImageDraw.Draw(page)
    text.text(
        (18, 14),
        "OneSheet Rescue  /  Which Reader V4 calls should a human review?",
        font_size=26,
        fill="white",
    )
    text.text(
        (18, 56),
        f"PHerc{spec['scroll']} / {spec['sid']}. Most flags by direction. Teal: V4 disagrees with reference. Orange: V4 agrees. Navy: outside queue.",
        font_size=17,
        fill="#c3d4dd",
    )
    for x, key in enumerate(
        [
            "Reference",
            "V4",
            "Fine scan",
            "V4 uncertain",
            "Three vs fine",
            "Fine opposition",
        ]
    ):
        text.text((18 + 237 * x, 96), key, font_size=20, fill="#95ded2")
    for i, direction in enumerate(("blank", "ink")):
        k = int(np.argmax([len(ids[i][0]) for ids in picks]))
        yy = 131 + i * 262
        ids, uncertain, opposing = picks[k][i]
        correct = label[k].ravel() == (i + 1)
        images = [
            target(label[k]),
            Image.fromarray(maps[2, k]),
            Image.fromarray(maps[3, k]),
        ]
        for selected in (uncertain, ids, opposing):
            rgb = np.full((128 * 128, 3), [14, 41, 58], dtype="u1")
            rgb[selected] = np.where(
                correct[selected, None], [245, 146, 72], [74, 220, 189]
            )
            images.append(Image.fromarray(rgb.reshape(128, 128, 3)))
        for j, img in enumerate(images):
            page.paste(
                img.resize((218, 218), Image.Resampling.NEAREST), (18 + 237 * j, yy)
            )
        y, x = pos[k]
        text.text(
            (19, yy + 225),
            f"V4 called {direction}  /  row {y}, col {x}  /  {len(ids):,} flags in this crop, {totals[direction]['budget']:,} across all {len(pos)} tiles",
            font_size=16,
            fill="white",
        )
    page.save(OUT / f"rescue-review-{spec['sid']}.png")


def evaluate(spec, info):
    sid = spec["sid"]
    path = TEST / (sid + ".npz")
    sample = TEST / (sid + "-review.npz")
    if (
        info["segment"] != spec["segment"]
        or spec["scroll"] != (PLAN["object"] if sid == SID else "0841")
        or digest(path) != spec["sha256"]
        or digest(sample) != info["sha256"]
    ):
        raise ValueError("unmatched V4 reference")
    with np.load(path) as a, np.load(sample) as b:
        pos, label = a["origin_yx"], a["label"]
        np.testing.assert_array_equal(pos, b["origin_yx"])
        maps = np.stack([b[k] for k in (*SCORES, "fine")])
    rows, picks = [], []
    queues = {k: np.zeros_like(label) for k in METHODS if k != "uniform"}
    for k, ((y, x), truth) in enumerate(zip(pos, label, strict=True)):
        picks.append([])
        for ink, candidates, ids, ranked in review(maps[:, k], truth > 0):
            errors = truth.ravel() != (int(ink) + 1)
            hit = int(errors[candidates].sum())
            counts = [
                int(errors[ids].sum()),
                hit * len(ids) / max(1, len(candidates)),
                *[int(errors[q].sum()) for q in ranked],
            ]
            rows.append(
                dict(
                    sid=sid,
                    row=int(y),
                    col=int(x),
                    call="ink" if ink else "blank",
                    support=len(candidates),
                    errors=hit,
                    budget=len(ids),
                    **dict(zip(METHODS, counts, strict=True)),
                )
            )
            picks[k].append((ids, ranked[0], ranked[1]))
            for q, selected in zip(queues.values(), [ids, *ranked], strict=True):
                q[k].ravel()[selected] = 1 + int(ink)
    by_tile = [
        {key: a[key] + b[key] for key in ("support", "errors", "budget", *METHODS)}
        for a, b in zip(rows[::2], rows[1::2], strict=True)
    ]
    rng = np.random.default_rng(PLAN["seed"])
    totals = {
        k: summarize(q, rng)
        for k, q in [("all", by_tile), ("blank", rows[::2]), ("ink", rows[1::2])]
    }
    np.savez_compressed(TEST / (sid + "-flags.npz"), origin_yx=pos, **queues)
    panels(spec, label, maps, picks, pos, totals)
    print(
        sid,
        totals["all"]["budget"],
        {k: float(v["found"]) for k, v in totals["all"]["methods"].items()},
    )
    return rows, totals


def main(acquire):
    specs = json.loads((TEST / "sources.json").read_text())
    if [s["sid"] for s in specs] != [SID, *REPLICATION]:
        raise ValueError("incomplete V4 evaluation")
    if acquire:
        write_json(SOURCE, {s["sid"]: prepare(s) for s in specs})
    sources_by_view = json.loads(SOURCE.read_text())
    rows, results = [], {}
    for spec in specs:
        sid = spec["sid"]
        records, results[sid] = evaluate(spec, sources_by_view[sid])
        rows.extend(records)
    passes = {
        k: all(
            results[s]["all"]["methods"]["opposing_fine"]["found"]
            > results[s]["all"]["methods"][k]["found"]
            for s in REPLICATION
        )
        for k in METHODS
        if k != "opposing_fine"
    }
    write_csv("rescue-review.csv", rows)
    write_json(
        OUT / "rescue-review.json", {"views": results, "replication_beats": passes}
    )
    print("0841 replication", passes)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prepare", action="store_true")
    main(cli.parse_args().prepare)
