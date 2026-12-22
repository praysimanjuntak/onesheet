"""Are the markers SwitchBench counts as false really on one sheet? A blind look at the CT.

draw    make numbered pictures of false alarms, found switches and clean spots, shuffled
score   compare the readers' answers with the hidden key
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from bridge import HOME
from field_panels import DARK, LIGHT, MUTED
from slip import kept_steps
from slip_field import lasagna
from slip_score import load
from sources import digest
from switch_panel import BEFORE, HIGH, WIDE, locate, section

PLAN = Path(__file__).with_name("recheck_protocol.json")
ROOT = HOME / "recheck"
SCALE, COLUMNS, ROWS = 2, 2, 5


def cases(bench, markers, seed):
    """Every false alarm, as many found switches, as many spots on clean runs."""
    from tools.switchbench_kit.scoring import CONFIRMED, cap_selection, near

    counted = cap_selection(bench, 3, 20260925)
    added = sorted(
        {
            e["patch"]
            for t in ("events", "negatives")
            for e in bench.raw[t]
            if e["subset"] == "new" and e["status"] == "confirmed"
        }
    )
    false, hits, clean = [], [], []
    for name in added:
        xyz = np.array(markers[name]).reshape(-1, 3)
        events = [e.points for e in bench.events[name]]
        close = np.concatenate(events) if events else np.empty((0, 3))
        wrong = np.zeros(len(xyz), bool)
        for run in bench.negatives[name]:
            if run.status != CONFIRMED:
                continue
            avoid = np.concatenate((close, xyz))
            far = ~near(avoid, run.verts, bench.mm) if len(avoid) else np.ones(len(run.verts), bool)
            clean += [(name, p.tolist()) for p in run.verts[far]]
            if len(xyz):
                bad = near(run.verts, xyz, bench.mm)
                if len(close):
                    bad &= ~near(close, xyz, bench.mm)
                wrong |= bad
        false += [(name, p.tolist()) for p in xyz[wrong]]
        for e in bench.events[name]:
            if e.status == CONFIRMED and e.index in counted and len(xyz):
                hit = xyz[near(e.points, xyz, bench.mm)]
                if len(hit):
                    hits.append((name, hit[0].tolist()))
    rng = np.random.default_rng(seed)
    n = len(false)
    out = [("false alarm", *c) for c in false]
    out += [("found switch", *hits[i]) for i in rng.permutation(len(hits))[:n]]
    out += [("clean spot", *clean[i]) for i in rng.permutation(len(clean))[:n]]
    return [out[i] for i in rng.permutation(len(out))], rng


def edge(kind, points, maps, spot, rng):
    """The marked edge, or for a clean spot an edge there in a random direction."""
    if kind != "clean spot":
        return locate(points, maps, np.array(spot))
    gap = np.linalg.norm(points - spot, axis=2)
    i, j = map(int, np.unravel_index(np.nanargmin(gap), gap.shape))
    for axis in rng.permutation(["row", "col"]):
        a, b = (i, j), (i, j + 1) if axis == "row" else (i + 1, j)
        if b[0] < len(points) and b[1] < points.shape[1] and np.isfinite(points[b]).all():
            return str(axis), a, b
    return str(axis), (a[0] - (axis == "col"), a[1] - (axis == "row")), a


def picture(cut):
    grey, line, *_ = cut
    low, high = np.percentile(grey[grey > 0], [1, 99.5])
    grey = (np.clip((grey.astype(float) - low) / (high - low), 0, 1) * 255).astype("u1")
    size = WIDE * SCALE, HIGH * SCALE
    image = Image.fromarray(grey).resize(size, Image.Resampling.BICUBIC).convert("RGB")
    pen = ImageDraw.Draw(image)
    line = [tuple(p) for p in line * SCALE]
    pen.line(line, fill=BEFORE, width=2)
    for p in line:
        pen.circle(p, 3, fill=BEFORE, outline=DARK)
    middle = size[0] // 2
    for y, tip in ((0, 14), (size[1], size[1] - 14)):
        pen.polygon([(middle - 8, y), (middle + 8, y), (middle, tip)], fill=LIGHT)
    return image


def draw():
    plan = json.loads(PLAN.read_text())
    bench, _, _ = load()
    markers = json.loads((HOME / "switch/trust-strict.json").read_text())
    chosen, rng = cases(bench, markers, plan["seed"])
    names = {c[1] for c in chosen}
    maps = {
        name: kept_steps(points, normals, density)
        for name, points, normals, density in lasagna(bench.geometry)
        if name in names
    }
    ROOT.mkdir(parents=True, exist_ok=True)
    key, images = [], []
    for kind, name, spot in chosen:
        points = bench.geometry[name]
        axis, a, b = edge(kind, points, maps[name], spot, rng)
        sys.stdout = open("/dev/null", "w")
        cut = section(points, axis, a, b, None)
        sys.stdout = sys.__stdout__
        images.append(picture(cut))
        key.append({"kind": kind, "patch": name, "axis": axis, "edge": [list(map(int, a)), list(map(int, b))]})
        print(f"picture {len(images)} of {len(chosen)}", flush=True)
    (ROOT / "key.json").write_text(json.dumps(key) + "\n")
    w, h = WIDE * SCALE, HIGH * SCALE
    each = COLUMNS * ROWS
    for s in range(0, len(images), each):
        sheet = Image.new("RGB", (COLUMNS * (w + 16) + 16, ROWS * (h + 40) + 8), DARK)
        pen = ImageDraw.Draw(sheet)
        for k, image in enumerate(images[s : s + each]):
            x, y = 16 + (k % COLUMNS) * (w + 16), 8 + (k // COLUMNS) * (h + 40)
            pen.text((x, y), f"{s + k + 1}", fill=LIGHT, font_size=24)
            sheet.paste(image, (x, y + 30))
        sheet.save(ROOT / f"sheet-{s // each + 1:02}.png")


def score(files):
    key = json.loads((ROOT / "key.json").read_text())
    result = {"protocol_sha256": digest(PLAN), "pictures": len(key), "readers": {}}
    answers = {Path(f).stem: json.loads(Path(f).read_text()) for f in files}
    kinds = ("found switch", "false alarm", "clean spot")
    for reader, given in answers.items():
        table = {k: {"yes": 0, "no": 0, "unclear": 0} for k in kinds}
        for i, row in enumerate(key, 1):
            table[row["kind"]][given[str(i)]] += 1
        result["readers"][reader] = table
    both = {k: [0, 0] for k in kinds}
    for i, row in enumerate(key, 1):
        both[row["kind"]][0] += all(a[str(i)] == "yes" for a in answers.values())
        both[row["kind"]][1] += 1
    result["every_reader_says_yes"] = both
    bar = json.loads(PLAN.read_text())["valid_if"]
    result["valid"] = all(
        t["found switch"]["yes"] >= bar["found_switch_yes_at_least"] * sum(t["found switch"].values())
        and t["clean spot"]["yes"] <= bar["clean_spot_yes_at_most"] * sum(t["clean spot"].values())
        for t in result["readers"].values()
    )
    result["cases"] = [{**r, **{k: a[str(i)] for k, a in answers.items()}} for i, r in enumerate(key, 1)]
    Path("results/recheck.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "cases"}, indent=1))


if __name__ == "__main__":
    draw() if sys.argv[1] == "draw" else score(sys.argv[2:])
