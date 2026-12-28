"""Two sets of labels for the same papyrus: as published, and put in place by Giovanni Pellerano. Which one makes the better reader?

real_labels.py run HOME BENCH OUT --start v3 --labels corrected --seed 0       trains one reader on and tests it
real_labels.py run HOME BENCH OUT --start v3 --labels none                     the released reader as it is
real_labels.py report HOME BENCH OUT                                           reads all results

HOME holds the two public readers (misplaced.py fetch HOME), ct.npy, labels.npy and blocks.json (make_blocks.py). BENCH is the
folder of OneSheet Bench: eight windows of four scrolls that neither reader has seen in training. Within a seed all arms see the same
crops in the same order; only the labels differ. Everything else, also the two measures, is that of misplaced.py.
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from misplaced import BATCH, CROP, LAYERS, RATE, TILE, WINDOWS, draw, load, place, reader

STARTS, LABELS, STEPS = ("v3", "m6"), ("published", "corrected"), 400


def train(net, home, start, labels, seed, device, steps, rate):
    ct, both = np.load(home / "ct.npy", mmap_mode="r"), np.load(home / "labels.npy")
    want_all, rng = both[:, LABELS.index(labels)], np.random.default_rng(seed)
    scroll = np.array([b["scroll"] for b in json.loads((home / "blocks.json").read_text())])
    names, known = sorted(set(scroll)), [np.argwhere((v[:, ::4, ::4] > 0).all(0)) * 4 for v in both]  # pixels both sets know
    best = torch.optim.AdamW(net.parameters(), rate, weight_decay=0.01)
    plan = torch.optim.lr_scheduler.OneCycleLR(best, rate, steps, pct_start=0.1)
    losses = []
    net.train()
    for _ in range(steps):
        crops, wants = [], []
        for _ in range(BATCH):
            k = rng.choice(np.flatnonzero(scroll == names[rng.integers(len(names))]))
            at, corner = known[k][rng.integers(len(known[k]))], rng.integers(CROP, size=2)
            i, j = (int(np.clip(v - c, 0, n - CROP)) for v, c, n in zip(at, corner, want_all.shape[1:]))
            crops.append(np.array(ct[k, :, i : i + CROP, j : j + CROP]))
            wants.append(want_all[k, i : i + CROP, j : j + CROP])
        want = torch.from_numpy(np.stack(wants)).to(device)
        loss = F.binary_cross_entropy_with_logits(draw(net, crops, start, device), (want == 2).float(), reduction="none")
        loss = (loss * (want > 0)).sum() / (want > 0).sum().clamp(min=1)
        best.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        best.step()
        plan.step()
        losses.append(loss.item())
    net.eval()
    return {"steps": steps, "rate": rate, "loss at the start and end": [round(float(np.mean(v)), 4) for v in (losses[:50], losses[-50:])]}


@torch.inference_mode()
def score(net, ct, label, start, device, off):
    """As in misplaced.py; besides, the same map moved back by the place the reader draws at, so that place and reading stand apart."""
    total, weight = np.zeros(label.shape, "f4"), np.zeros(label.shape, "f4")
    hann = np.outer(*2 * [np.hanning(TILE + 2)[1:-1]]).astype("f4") + 1e-4
    ends = [sorted({*range(0, n - TILE, TILE // 2), n - TILE}) for n in label.shape]
    views = [np.s_[y : y + TILE, x : x + TILE] for y in ends[0] for x in ends[1]]
    views = [v for v in views if (label[v] > 0).any()]
    for i in range(0, len(views), 4):
        part = views[i : i + 4]
        maps = draw(net, [np.array(ct[(LAYERS, *v)]) for v in part], start, device)
        for v, m in zip(part, maps.cpu().numpy()):
            total[v] += m * hann
            weight[v] += hann
    known, out = label > 0, {}
    whole = np.where(weight > 0, total / np.maximum(weight, 1e-6), -1e3)
    for name, m in (("", whole), (" at its own place", np.roll(whole, tuple(-int(round(v)) for v in off), (0, 1)))):
        s, ink = m[known], label[known] == 2
        ink = ink[np.argsort(-s, kind="stable")]
        hit, false = np.cumsum(ink), np.cumsum(~ink)
        at, precision = np.searchsorted(hit, 0.8 * hit[-1]), hit / np.arange(1, len(ink) + 1)
        out["ap" + name] = round(float(precision[ink].mean()), 4)
        out["blank called ink" + name] = round(float(false[at] / false[-1]), 4)
    return out


def run(home, root, out, start, labels, seed, device, steps, rate, only=()):
    file = out / f"{start}-{labels}-{seed}.json"
    if file.exists():
        return
    t, test, about = time.time(), {}, {}
    net = reader(home, start).to(device)
    if labels != "none":
        about = train(net, home, start, labels, seed, device, steps, rate)
    trained = time.time() - t
    for name, (ct, label) in load(root, only or WINDOWS).items():
        tiles = place(net, ct, label, start, device)
        test[name] = {"tiles": tiles, **score(net, ct, label, start, device, np.median([v[:2] for v in tiles], 0))}
    about |= {"start": start, "labels": labels, "seed": seed, "test": test, "device": device, "seconds": [round(trained), round(time.time() - t - trained)]}
    if device == "cuda":
        about["card"] = [torch.cuda.get_device_name(), round(torch.cuda.max_memory_reserved() / 2**20)]
    out.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(about) + "\n")
    print(f"{file.stem:18s} {line(means(about))} {about['seconds']} s {about.get('card', '')} loss {about.get('loss at the start and end', '')}", flush=True)


KEYS = ("ap", "blank called ink", "ap at its own place", "blank called ink at its own place")


def means(result):
    """Per scroll the median place of all tiles and the mean scores of its windows, then the mean of the four scrolls."""
    scrolls = {}
    for name, r in result["test"].items():
        scrolls.setdefault(WINDOWS[name], []).append(r)
    return np.mean([[*np.median([t[:2] for r in g for t in r["tiles"]], 0), *(np.mean([r[k] for r in g]) for k in KEYS)] for g in scrolls.values()], 0)


def line(m):
    return f"down {m[0]:+.2f} right {m[1]:+.2f} off {np.hypot(m[0], m[1]):.2f} | ap {m[2]:.3f} blank {m[3]:.1%} | at its own place ap {m[4]:.3f} blank {m[5]:.1%}"


def report(out):
    table = {}
    for f in sorted(out.glob("*.json")):
        r = json.loads(f.read_text())
        table.setdefault((r["start"], r["labels"]), []).append(means(r))
    for (s, l), v in table.items():
        print(f"{s} {l:10s} readers {len(v)} | {line(np.mean(v, 0))} | off, one by one {' '.join(f'{np.hypot(*m[:2]):.2f}' for m in v)}")
    if all((s, l) in table for s in STARTS for l in LABELS):
        at = {k: np.mean(v, 0) for k, v in table.items()}
        off = {k: np.hypot(*v[:2]) for k, v in at.items()}
        print(json.dumps({
            "1 V3 draws at least 2 px closer after the corrected labels": bool(off["v3", "published"] - off["v3", "corrected"] >= 2),
            "2 M6 draws at least 2 px further off after the published labels": bool(off["m6", "published"] - off["m6", "corrected"] >= 2),
            "3 average precision is higher after the corrected labels, both starts": bool(all(at[s, "corrected"][2] > at[s, "published"][2] for s in STARTS)),
        }, indent=1))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    cli.add_argument("what", choices=("run", "report"))
    for n in ("home", "bench", "out"):
        cli.add_argument(n, type=Path)
    cli.add_argument("--start", choices=STARTS)
    cli.add_argument("--labels", choices=(*LABELS, "none"))
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--steps", type=int, default=STEPS)
    cli.add_argument("--rate", type=float, default=RATE)
    cli.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    cli.add_argument("--only", nargs="+", default=(), choices=WINDOWS, help="for a trial: just these windows")
    a = cli.parse_args()
    torch.set_num_threads(4)
    report(a.out) if a.what == "report" else run(a.home, a.bench, a.out, a.start, a.labels, a.seed, a.device, a.steps, a.rate, a.only)
