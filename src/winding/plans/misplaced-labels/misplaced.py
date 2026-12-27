"""Do misplaced training labels move the ink that a reader draws on scrolls it has never seen? And can that be cured?

misplaced.py fetch HOME                                                  the two public readers, checked by SHA-256
misplaced.py run HOME BENCH OUT --fold A --arm 50 --seed 0               trains one reader on and tests it
misplaced.py run HOME BENCH OUT --fold A --arm untouched                 the released reader as it is
misplaced.py report HOME BENCH OUT                                       reads all results

A released reader is trained on, on two scrolls it has not seen, and tested on two others. All arms start from Rectina M6,
which draws its ink in the right place. In the arm 50 half of the training blocks (512 x 512 pixels) has its labels 7 pixels
too far down and right, the error of Villa issue 2243. "turned" arms turn and flip every training crop at random.
Reader V3 is only here for label_place.py, which looks where the labels of the windows lie before anything is moved.

BENCH is the folder of OneSheet Bench: labels/*.npy and ct/*.npy, eight windows of four scrolls. They are test data: these
readers answer this one question, never use them or these windows for a real reader.
"""

import argparse
import importlib.util
import json
import sys
import time
import urllib.request
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from scipy.signal import correlate
from torch import nn
from torch.nn import functional as F

WINDOWS = {
    "20260220213127": "0841",
    "20260220214732": "0841",
    "20260221022814": "0841",
    "w058": "1447",
    "w060": "1447",
    "ec_11_994172024_19_22": "0306B",
    "w074_retraced": "0306B",
    "z11_hand_strokes_v1": "0846B",
}
FOLDS = {"A": ("0841", "0846B"), "B": ("1447", "0306B")}  # these train, the others test
# Share of the training blocks with moved labels, crops turned at random, the reader it starts from.
ARMS = {
    "0": (0.0, False, "m6"),
    "50": (0.5, False, "m6"),
    "100": (1.0, False, "m6"),
    "0 turned": (0.0, True, "m6"),
    "100 turned": (1.0, True, "m6"),
}
UNTOUCHED = {"untouched": "m6"}
HF = "https://huggingface.co"
FILES = {
    "model.py": (
        "https://raw.githubusercontent.com/archie-fox/vesuvius-lite/ac7e8f1d8eff7df313c6ba99795921f85af3bc74/vesuvius_lite/model.py",
        "6fbf7a43c5031fc2bd10cb2253712c74d02b20eb20546c073c1d70a6e2ac7221",
    ),
    "m6.pth": (
        f"{HF}/evilaliv3/rectina/resolve/237afe255f8bc31ba10c8e8b2f751cba47ba4b70/m6/ckpt_020000.pth",
        "586d06892d9967f86d78ca45d57f648c519e1f26cc1139633032d21ff03839b7",
    ),
    "v3.pth": (
        "https://huggingface.co/domenicor046/reader-v3/resolve/aee1d64bced4eb35546348f3d276b9e2a0b99c46/reader-v3.pth",
        "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a",
    ),
}
MOVED, CROP, TILE, BATCH, LAYERS = 7, 256, 384, 4, slice(2, 19)
STEPS, RATE = 400, 3e-5


def fetch(home):
    home.mkdir(parents=True, exist_ok=True)
    for name, (url, want) in FILES.items():
        file = home / name
        if not file.exists():
            part = home / f"{name}.part"
            urllib.request.urlretrieve(url, part)
            part.rename(file)
        got = sha256(file.read_bytes()).hexdigest()
        if not got.startswith(want):
            raise SystemExit(f"{name}: SHA-256 {got}, expected {want}")
        print(f"{name:9s} {file.stat().st_size / 1e6:6.1f} MB  {got}")


def reader(home, start):
    spec = importlib.util.spec_from_file_location("lite_model", home / "model.py")
    lite = importlib.util.module_from_spec(spec)
    sys.modules["lite_model"] = lite
    spec.loader.exec_module(lite)
    return lite.load_public_reader(home / f"{start}.pth")


def even(tile, start):
    """The grey levels of one crop as the reader was trained on them: M6 robust (median, 1 to 99%), V3 mean and spread."""
    x = tile.astype("f4") / 255
    if start == "v3":
        return ((x - x.mean()) / max(float(x.std()), 1e-6)).astype("f4")
    x = np.clip(x, *np.percentile(x, (1, 99)))
    middle = np.median(x)
    spread = 1.4826 * np.median(np.abs(x - middle))
    return ((x - middle) / (spread if spread > 1e-6 else max(float(x.std()), 1e-6))).astype("f4")


def misplaced(name, y, x, share):
    """Whether the labels of this training block are moved. The same blocks in every arm and seed."""
    block = f"{name}/{y // 512}/{x // 512}".encode()
    return int(sha256(block).hexdigest()[:8], 16) / 2**32 < share


def draw(net, tiles, start, device):
    """Logits of a stack of crops [N, 17, H, W]."""
    x = torch.from_numpy(np.stack([even(t, start) for t in tiles]))[:, None]
    with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
        return net(x.to(device, non_blocking=True))[:, 0].float()


def train(net, data, arm, seed, device, steps, rate):
    share, turned, start = ARMS[arm]
    rng = np.random.default_rng(seed)
    best = torch.optim.AdamW(net.parameters(), rate, weight_decay=0.01)
    plan = torch.optim.lr_scheduler.OneCycleLR(best, rate, steps, pct_start=0.1)
    known = {n: np.argwhere(label[::4, ::4] > 0) * 4 for n, (_, label) in data.items()}
    names = list(data)
    weight = np.array([len(known[n]) for n in names], float)
    moved, losses = 0, []
    net.train()
    for _ in range(steps):
        crops, wants = [], []
        for _ in range(BATCH):
            name = names[rng.choice(len(names), p=weight / weight.sum())]
            ct, label = data[name]
            y, x = known[name][rng.integers(len(known[name]))]
            corner = rng.integers(CROP, size=2)
            turn, flip = rng.integers(4), rng.integers(2)
            i, j = (int(np.clip(v - c, MOVED, n - CROP)) for v, c, n in zip((y, x), corner, label.shape))
            off = MOVED * misplaced(name, y, x, share)
            moved += off > 0
            crop = np.array(ct[LAYERS, i : i + CROP, j : j + CROP])
            want = label[i - off : i - off + CROP, j - off : j - off + CROP]
            if turned:
                crop = np.rot90(crop, turn, (1, 2))
                want = np.rot90(want, turn)
                if flip:
                    crop, want = crop[:, :, ::-1], want[:, ::-1]
            crops.append(crop)
            wants.append(want)
        want = torch.from_numpy(np.stack(wants)).to(device)
        loss = F.binary_cross_entropy_with_logits(
            draw(net, crops, start, device), (want == 2).float(), reduction="none"
        )
        loss = (loss * (want > 0)).sum() / (want > 0).sum()
        best.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        best.step()
        plan.step()
        losses.append(loss.item())
    net.eval()
    return {
        "crops with moved labels": round(moved / steps / BATCH, 3),
        "loss at the start and end": [round(float(np.mean(v)), 4) for v in (losses[:50], losses[-50:])],
    }


def sums(a, size):
    a = np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return a[size:, size:] - a[:-size, size:] - a[size:, :-size] + a[:-size, :-size]


def displacement(a, b):
    """Where b lies relative to a, positive down and right. As in placement.py, which found planted 7 pixels to 0.043."""
    template = (a - gaussian_filter(a, 24))[48:-48, 48:-48]
    template = template - template.mean()
    field = (b - gaussian_filter(b, 24))[24:-24, 24:-24]
    size = len(template)
    spread = sums(field**2, size) - sums(field, size) ** 2 / template.size
    den = np.sqrt((template**2).sum() * np.maximum(spread, 0))
    if not np.isfinite(den).all() or not den.all():
        return None
    surface = correlate(field, template, mode="valid", method="fft") / den
    y, x = np.unravel_index(surface.argmax(), surface.shape)

    def refine(line, i):
        if i in (0, len(line) - 1):
            return float(i - 24)
        left, mid, right = line[i - 1 : i + 2]
        curve = left - 2 * mid + right
        return i - 24 + (0.5 * (left - right) / curve if curve else 0.0)

    return [refine(surface[:, x], y), refine(surface[y], x), float(surface[y, x])]


def tiles(ct, label):
    """Up to 24 tiles spread evenly over the window, with papyrus nearly everywhere."""
    grid = [
        (y, x)
        for y in range(0, label.shape[0] - TILE + 1, TILE)
        for x in range(0, label.shape[1] - TILE + 1, TILE)
        if (ct[10, y : y + TILE, x : x + TILE] > 0).mean() > 0.9
    ]
    pick = np.unique(np.rint(np.linspace(0, len(grid) - 1, min(24, len(grid)))))
    return [grid[int(i)] for i in pick]


@torch.inference_mode()
def place(net, ct, label, start, device):
    """How far down and right of its true place the reader draws: half the way between a tile and the same tile read upside down."""
    out = []
    for y, x in tiles(ct, label):
        tile = np.array(ct[LAYERS, y : y + TILE, x : x + TILE])
        both = draw(net, [tile, tile[:, ::-1, ::-1]], start, device).cpu().numpy()
        found = displacement(both[1, ::-1, ::-1].astype("f8"), both[0].astype("f8"))
        if found:
            out.append([found[0] / 2, found[1] / 2, found[2]])
    return out


@torch.inference_mode()
def score(net, ct, label, start, device):
    """Average precision, and the share of blank papyrus called ink where 80% of the ink is found."""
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
    known = label > 0
    s, ink = (total / np.maximum(weight, 1e-6))[known], label[known] == 2
    ink = ink[np.argsort(-s, kind="stable")]
    hit, false = np.cumsum(ink), np.cumsum(~ink)
    at = np.searchsorted(hit, 0.8 * hit[-1])
    precision = hit / np.arange(1, len(ink) + 1)
    return {
        "ap": round(float(precision[ink].mean()), 4),
        "blank called ink": round(float(false[at] / false[-1]), 4),
    }


def load(root, names):
    return {n: (np.load(root / "ct" / f"{n}.npy", mmap_mode="r"), np.load(root / "labels" / f"{n}.npy")) for n in names}


def run(home, root, out, fold, arm, seed, device, steps, rate, only=()):
    file = out / f"{fold}-{arm.replace(' ', '-')}-{seed}.json"
    if file.exists():
        return
    t = time.time()
    start = UNTOUCHED.get(arm) or ARMS[arm][2]
    seen = [n for n, s in WINDOWS.items() if s in FOLDS[fold]]
    net, about, test = reader(home, start).to(device), {}, {}
    if arm not in UNTOUCHED:
        about = train(net, load(root, seen), arm, seed, device, steps, rate)
        about |= {"steps": steps, "rate": rate}
    trained = time.time() - t
    for name, (ct, label) in load(root, only or set(WINDOWS) - set(seen)).items():
        test[name] = {"tiles": place(net, ct, label, start, device)}
        test[name] |= score(net, ct, label, start, device)
    about |= {"fold": fold, "arm": arm, "seed": seed, "test": test, "device": device}
    if device == "cuda":
        about["card"] = [torch.cuda.get_device_name(), round(torch.cuda.max_memory_reserved() / 2**20)]
    about["seconds"] = [round(trained), round(time.time() - t - trained)]
    out.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(about) + "\n")
    y, x, ap, blank = scroll_means(about)
    print(
        f"{file.stem:18s} down {y:+.2f} right {x:+.2f} ap {ap:.3f} blank {blank:.1%} {about['seconds']} s {about.get('card', '')} loss {about.get('loss at the start and end', '')}",
        flush=True,
    )


def scroll_means(result):
    """Per scroll the median place of all tiles, and the mean scores of its windows. Then the mean of the scrolls."""
    scrolls = {}
    for name, r in result["test"].items():
        scrolls.setdefault(WINDOWS[name], []).append(r)
    rows = []
    for group in scrolls.values():
        at = np.median([t[:2] for r in group for t in r["tiles"]], 0)
        rows.append([*at, *(np.mean([r[k] for r in group]) for k in ("ap", "blank called ink"))])
    return np.mean(rows, 0)


def claims(table):
    """table[fold][arm]: rows of down, right, ap, blank, one per seed. The four claims of the plan."""
    at = {f: {a: np.mean(v, 0)[:2] for a, v in arms.items()} for f, arms in table.items()}
    return {
        "moved labels move the ink": all((at[f]["100"] - at[f]["0"] >= 3.5).all() for f in FOLDS),
        "the more, the further": all(at[f]["0"].mean() < at[f]["50"].mean() < at[f]["100"].mean() for f in FOLDS),
        "turning the crops undoes it": all((np.abs(at[f]["100 turned"] - at[f]["0 turned"]) <= 1).all() for f in FOLDS),
        "real errors are copied too": at["B"]["0"][0] - at["A"]["0"][0] >= 3,
    }


def results(out):
    table = {}
    for f in sorted(out.glob("[AB]-*.json")):
        r = json.loads(f.read_text())
        table.setdefault(r["fold"], {}).setdefault(r["arm"], []).append(scroll_means(r))
    return table


def report(out):
    table = results(out)
    for f, arms in table.items():
        for a in [*UNTOUCHED, *ARMS]:
            if a in arms:
                y, x, ap, blank = np.mean(arms[a], 0)
                print(
                    f"fold {f} {a:12s} runs {len(arms[a])} down {y:+.2f} right {x:+.2f} | ap {ap:.3f} blank {blank:.1%}"
                )
    if set(table) == set(FOLDS) and all(set(ARMS) <= set(v) for v in table.values()):
        print(json.dumps({k: bool(v) for k, v in claims(table).items()}, indent=1))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    cli.add_argument("what", choices=("fetch", "run", "report"))
    cli.add_argument("home", type=Path)
    cli.add_argument("bench", type=Path, nargs="?")
    cli.add_argument("out", type=Path, nargs="?")
    cli.add_argument("--fold", choices=FOLDS)
    cli.add_argument("--arm", choices=[*ARMS, *UNTOUCHED])
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--steps", type=int, default=STEPS)
    cli.add_argument("--rate", type=float, default=RATE)
    cli.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--only", nargs="+", default=(), choices=WINDOWS, help="for a trial: just these windows")
    a = cli.parse_args()
    torch.set_num_threads(a.threads)
    if a.what == "fetch":
        fetch(a.home)
    elif a.what == "report":
        report(a.out)
    else:
        run(a.home, a.bench, a.out, a.fold, a.arm, a.seed, a.device, a.steps, a.rate, a.only)
