"""Build the reusable fusion training set strictly from public PHerc0814 inputs."""

import argparse
import json
from pathlib import Path

import numpy as np

from bench_precision import verify
from fusion import PLAN, READERS, ROOT
from halo import MANIFEST, load, window
from sources import digest


def centers():
    verify(MANIFEST, PLAN["halo_sha256"])
    return json.loads(MANIFEST.read_text())["segments"]


def predict(name):
    from field_infer import MODELS, runner, sources
    from sources import fetch

    url, sha = list(sources(name))[-1]
    fn = runner(fetch(url, MODELS / Path(url).name, sha), 2)
    ROOT.mkdir(exist_ok=True, parents=True)
    records = []
    for sid, meta in centers().items():
        d = load(sid)
        for i in range(meta["centers"]):
            a = window(d, i)[:, 64:320, 64:320].astype("f4")
            x = ((a - a.mean()) / max(float(a.std()), 1e-6))[None, None]
            logits = fn(x)[64:192, 64:192]
            if logits.shape != (128, 128) or not np.isfinite(logits).all():
                raise ValueError("wrong DynConv output: " + name)
            records.append(1 / (1 + np.exp(-np.clip(logits, -40, 40))))
        print(name, sid, len(records), flush=True)
    np.save(ROOT / (name + ".npy"), np.stack(records))


def matched(fine, dual, valid, rng):
    single = np.zeros_like(dual)
    for c, ok in [(1, (fine > 0) & (fine <= 64)), (2, fine >= 128)]:
        support = valid & ok
        if ((dual == c) & ~support).any():
            raise ValueError("inconsistent fine support or CT")
        choice = rng.choice(
            np.flatnonzero(support), int((dual == c).sum()), replace=False
        )
        single.flat[choice] = c
    return single


def build():
    verify(Path("results/rescue-manifest.json"), PLAN["rescue_sha256"])
    sources = json.loads(Path("results/rescue-manifest.json").read_text())["segments"]
    rng = np.random.default_rng(PLAN["seed"])
    rows = []
    for sid in centers():
        meta = sources[sid]
        if meta["scroll"] != "0814":
            raise ValueError("unexpected training object")
        d = load(sid)
        known = {}
        for suffix, key in [(".npz", "chips_sha256"), ("-extra.npz", "extra_sha256")]:
            p = Path("data/rescue/train") / (sid + suffix)
            verify(p, meta[key])
            with np.load(p) as z:
                for pos, fine, target in zip(
                    z["origin_yx"], z["fine"], z["target"], strict=True
                ):
                    known[tuple(pos)] = (fine, target)
        for i, pos in enumerate(d["origin_yx"]):
            fine, dual = known[tuple(pos)]
            valid = d["ct"][d["tiles"][i, 1, 1]].any(0)
            rows.append((sid, pos, matched(fine, dual, valid, rng), dual))
    sid, pos, single, dual = zip(*rows, strict=True)
    prob = np.stack(
        [np.load(ROOT / (k + ".npy"), mmap_mode="r") for k in READERS], axis=1
    )
    path = ROOT / "train.npz"
    np.savez_compressed(
        path,
        readers=READERS,
        sid=sid,
        origin_yx=pos,
        single=single,
        dual=dual,
        prob=prob,
    )
    print(path, len(rows), digest(path))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=[*READERS, "pack"])
    action = cli.parse_args().action
    if action == "pack":
        build()
    else:
        predict(action)
