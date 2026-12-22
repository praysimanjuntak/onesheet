"""Score negative-label selection on the eight public single-pass Duet maps."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from blank_selection import PLAN, lower_half, tiles
from pack import write_json
from score import DATA, OUT, write_csv
from sources import digest

METHODS = (
    "dual",
    "reader",
    "argus",
    "blend",
    "reader_local",
    "argus_local",
    "raw_ranks",
    "shuffled",
    "uniform_expected",
)


def measure(reader, argus, labels, cutoff, rng):
    if labels.shape != reader.shape or labels.dtype != np.uint8 or labels.max() > 2:
        raise ValueError("expected aligned 0 ignored, 1 blank, 2 ink reference")
    eligible = (labels != 0) & (reader <= cutoff)
    cells = defaultdict(lambda: np.zeros(1 + len(METHODS)))
    fixes = introduced = swapped = 0
    for pos, local in tiles(eligible, reader, argus):
        a, b = map(rankdata, local)
        p, q = reader[pos], argus[pos]
        orders = (
            a + b,
            p,
            q,
            p.astype("i4") + q,
            a,
            b,
            rankdata(p) + rankdata(q),
            a + rng.permutation(b),
        )
        indices = [lower_half(order) for order in orders]
        n = len(p) // 2
        if any(len(idx) != n for idx in indices):
            raise ValueError("unmatched local counts")
        ink = labels[pos] == 2
        actual = [int(ink[idx].sum()) for idx in indices]
        group = tuple(int(axis[0]) // 384 for axis in pos)
        cells[group] += [n, *actual, n * ink.mean()]
        both = np.zeros(len(p), bool)
        both[indices[0]] = True
        common = indices[1][both[indices[1]]]
        shared_errors = int(ink[common].sum())
        swapped += n - len(common)
        fixes += actual[1] - shared_errors
        introduced += actual[0] - shared_errors
    if not cells:
        raise ValueError("no selectable proposals")
    blocks = np.stack(list(cells.values()))
    kept, *errors = blocks.sum(axis=0)
    counts = dict(zip(METHODS, errors, strict=True))
    if counts["reader"] - counts["dual"] != fixes - introduced:
        raise ValueError("inconsistent paired change counts")
    row = {
        "support": int(np.count_nonzero(labels)),
        "candidates": int(eligible.sum()),
        "selected": int(kept),
        "cells": len(blocks),
        "swapped": swapped,
        "fixes": fixes,
        "introduced": introduced,
        **{
            k: int(v) if k != "uniform_expected" else float(v)
            for k, v in counts.items()
        },
    }
    return row, blocks


def rates(blocks, rng):
    """First row is observed; all other rows resample cells, not pixels."""
    n = len(blocks)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=PLAN["draws"])
    totals = np.vstack((blocks.sum(0), weights @ blocks))
    return totals[:, 1:] / totals[:, :1]


def summarize(matrix):
    return {
        "rates": dict(zip(METHODS, matrix[0].tolist(), strict=True)),
        "delta_dual_minus_control_95": {
            name: np.quantile(matrix[1:, 0] - matrix[1:, i], [0.025, 0.975]).tolist()
            for i, name in enumerate(METHODS[1:], 1)
        },
    }


def decision(scrolls, macro):
    failures = [
        f"{obj}: not below Reader"
        for obj, r in scrolls.items()
        if r["dual"] >= r["reader"]
    ]
    if macro["dual"] > 0.90 * macro["reader"]:
        failures.append("less than 10% relative reduction")
    for k in METHODS[2:]:
        if macro["dual"] >= macro[k]:
            failures.append(f"equal-scroll mean not below {k}")
    return {"advance": not failures, "failures": failures}


def inputs():
    maps = DATA / "duet"
    for folder in (DATA / "v3/test", DATA / "consensus/fresh"):
        hashes = {
            name: sha
            for sha, name in (
                s.split("  ") for s in (folder / "SHA256SUMS").read_text().splitlines()
            )
        }
        for case in json.loads((folder / "cases.json").read_text()):
            scroll, sid = case["scroll"], case["sid"]
            if sid not in PLAN["views"].get(scroll, []):
                continue
            paths = [maps / d / f"{sid}-base.npy" for d in ("maps", "argus/maps")]
            ref = folder / f"{sid}-labels.npy"
            if digest(ref) != hashes[ref.name]:
                raise ValueError(f"reference checksum changed: {sid}")
            label = np.load(ref, mmap_mode="r")
            if list(label.shape) != case["shape"]:
                raise ValueError(f"reference shape changed: {sid}")
            yield scroll, sid, paths, ref, label


def main():
    rows, sources, reports = [], {}, {}
    arms = {"primary": 32767, "strict": 16383}
    draws = {arm: defaultdict(list) for arm in arms}
    rng = np.random.default_rng(PLAN["seed"])
    for scroll, sid, paths, ref, label in inputs():
        if sid in sources:
            raise ValueError(f"duplicate view: {sid}")
        sources[sid] = {str(p): digest(p) for p in (*paths, ref)}
        reader, argus = (np.load(p, mmap_mode="r") for p in paths)
        for arm, cutoff in arms.items():
            row, blocks = measure(reader, argus, label, cutoff, rng)
            rows.append(dict(scroll=scroll, sid=sid, pool=arm, **row))
            draws[arm][scroll].append(rates(blocks, rng))
            print(
                scroll,
                sid,
                arm,
                row["selected"],
                row["reader"],
                row["dual"],
                flush=True,
            )
    if set(sources) != {sid for names in PLAN["views"].values() for sid in names}:
        raise ValueError("missing evaluation views")
    for arm, by_scroll in draws.items():
        means = {obj: np.mean(views, axis=0) for obj, views in by_scroll.items()}
        reports[arm] = {
            "scrolls": {obj: summarize(m) for obj, m in means.items()},
            "equal_scroll": summarize(np.mean(list(means.values()), axis=0)),
        }
    primary = reports["primary"]
    verdict = decision(
        {obj: s["rates"] for obj, s in primary["scrolls"].items()},
        primary["equal_scroll"]["rates"],
    )
    write_csv("blank.csv", rows)
    write_json(
        OUT / "blank.json",
        {
            "protocol_sha256": digest(Path(__file__).with_name("blank_protocol.json")),
            "source_sha256": sources,
            **reports,
            "decision": verdict,
        },
    )
    print(primary["equal_scroll"], verdict)


if __name__ == "__main__":
    main()
