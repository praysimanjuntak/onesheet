"""SwitchBench's unmodified v1 builder on patches its key never covered.

Copy this file into a clone of github.com/colinrobinson-labs/scroll-audits at the revision in
fresh_protocol.json and run it there, with huggingface_hub installed.

setup              reviewed meshes, umbilicus, patch order and the published level-0 rule
validate           relabel eight patches he already labelled and compare with his key
build START END N  label positions START to END of his order with N workers, resuming
key START END      level-0 verdicts, then the answer key in his file format

His run_new() refuses to start after 30 September 2026, so this calls the same per-patch functions
in the same order. Legacy full-size traces (auto_grown_w*) are left out: they need 9 GB of memory.
"""

import json
import sys
import time
from datetime import UTC, datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from tools.switchbench import confirm_l0, corpus_v1, evaluate_v1, geom, pull, report_v1

RULE = {"sigma": 1.5, "end_zone": 0.15, "min_dark": 3.0, "q": 30, "mid_bias": 0.15}
KEY = "results/switchbench_natural_v1_events.json"
DATA, V1 = geom.DATA, corpus_v1.V1
ORDER = DATA / "unverified_order.json"
STOP = datetime(2026, 12, 27, 12, tzinfo=UTC).timestamp()  # fresh_protocol.json


def seeded(names):
    return [names[i] for i in np.random.default_rng(20260925).permutation(len(names))]


def setup():
    from huggingface_hub import download_bucket_files, list_bucket_tree

    DATA.mkdir(parents=True, exist_ok=True)
    V1.mkdir(parents=True, exist_ok=True)
    (V1 / "ct_rule_l0.json").write_text(json.dumps({"chosen": RULE}))
    folder = pull.ROOT + "/unverified_patches/"
    order = seeded(
        sorted(
            f.path[len(folder) :]
            for f in list_bucket_tree(
                pull.BUCKET, prefix=folder, recursive=False, token=False
            )
            if type(f).__name__ == "BucketFolder"
        )
    )
    place = {name: i for i, name in enumerate(order)}
    for e in json.loads(Path(KEY).read_text())["events"]:
        low, high = (0, 3000) if e["subset"] == "v0" else (3000, 10000)
        if not low <= place[e["patch"]] < high:
            raise SystemExit("this is not the order his key was built from")
    ORDER.write_text(json.dumps(order))
    download_bucket_files(
        pull.BUCKET,
        [(pull.ROOT + "/umbilicus.json", str(DATA / "umbilicus.json"))],
        raise_on_missing_files=True,
        token=False,
    )
    folder = pull.ROOT + "/verified_patches/"
    files = [
        (f.path, f.size)
        for f in list_bucket_tree(
            pull.BUCKET, prefix=folder, recursive=True, token=False
        )
        if type(f).__name__ == "BucketFile"
    ]
    (DATA / "verified_files.json").write_text(json.dumps(files))
    pull.pull_verified()


def positions(start, end):
    return [
        n
        for n in json.loads(ORDER.read_text())[start:end]
        if not n.startswith("auto_grown_w")
    ]


def label(names, workers):
    corpus_v1.CORPUS1.mkdir(parents=True, exist_ok=True)
    names = [n for n in names if not (corpus_v1.CORPUS1 / f"{n}.json").exists()]
    began, seen = time.time(), 0

    def feed():
        for i in range(0, len(names), 150):
            pull.pull_unverified(names[i : i + 150])
            for name in names[i : i + 150]:
                if time.time() > STOP:
                    return
                yield "new", name

    with Pool(workers) as pool:
        for n, r in enumerate(pool.imap(corpus_v1.process, feed()), 1):
            seen += bool(r.get("in_sample"))
            if n % 50 == 0:
                pace = (time.time() - began) / n
                print(time.strftime("%d %H:%M"), n, "of", len(names), "in sample", seen, f"{pace:.1f} s each", flush=True)  # fmt: skip


def export(names, source):
    wanted = set(names)
    records = [r for r in evaluate_v1.load_pooled() if r["patch"] in wanted]
    path = report_v1.events_file(records)
    key = json.loads(path.read_text())
    key["source"] = source
    path.write_text(json.dumps(key, separators=(",", ":")))
    print(
        path,
        len(names),
        "patches,",
        len(records),
        "in sample,",
        len(key["events"]),
        "events",
    )


def validate():
    his = json.loads(Path(KEY).read_text())
    new = sorted(
        {
            e["patch"]
            for e in his["events"]
            if e["subset"] == "new"
            and e["status"] == "confirmed"
            and not e["patch"].startswith("auto_grown_w")
        }
    )
    names = [
        new[i] for i in np.random.default_rng(1).choice(len(new), 8, replace=False)
    ]
    label(names, 1)
    confirm_l0.main(4)
    export(names, "validation")
    mine = json.loads((V1 / "switchbench_v1_events.json").read_text())
    for part in ("events", "negatives"):
        a, b = (
            sorted(
                json.dumps(r, sort_keys=True) for r in doc[part] if r["patch"] in names
            )
            for doc in (mine, his)
        )
        print(part, len(a), len(b), "IDENTICAL" if a == b else "DIFFERENT")


if __name__ == "__main__":
    mode, numbers = sys.argv[1], [int(a) for a in sys.argv[2:]]
    if mode == "setup":
        setup()
    elif mode == "validate":
        validate()
    elif mode == "build":
        label(positions(*numbers[:2]), numbers[2])
    elif mode == "key":
        todo = positions(*numbers)
        if any(not (corpus_v1.CORPUS1 / f"{n}.json").exists() for n in todo):
            raise SystemExit("some of these positions are not labelled yet")
        confirm_l0.main(4)
        export(todo, f"SwitchBench v1 builder, seeded order 20260925, positions {numbers[0] + 1}-{numbers[1]}")  # fmt: skip
