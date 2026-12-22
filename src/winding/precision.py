"""If you open the marker list, how many markers are real? A blind look at three scrolls.

draw    numbered CT pictures of random markers and random unmarked places, shuffled
score   compare the readers' answers with the hidden key
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from bridge import HOME
from field_panels import DARK, LIGHT
from recheck import COLUMNS, ROWS, SCALE, edge, picture
from slip_score import load
from sources import digest
from switch_panel import HIGH, WIDE, section

PLAN = Path(__file__).with_name("precision_protocol.json")
ROOT = HOME / "precision"
MM = 1000 / 9.6


def meshes(scroll):
    """Mesh grids and their strict v0.16 markers."""
    if scroll == "PHercParis4":
        found = json.loads((HOME / "switch/trust-strict.json").read_text())
        return load()[0].geometry, found
    folder = ROOT / scroll
    found = json.loads((folder / "markers.json").read_text())
    return {k: np.load(folder / f"{k}.npy").astype("f8") for k in found}, found


def choose(grids, found, shape, rng, markers, spots):
    """Markers drawn evenly from the whole list, then vertices over 1 mm from any marker."""

    def fits(p):
        """The picture needs 160 voxels of scan on every side."""
        return bool(
            np.all((np.array(p) > 160) & (np.array(p) < np.array(shape)[::-1] - 160))
        )

    every = [(k, p) for k in sorted(found) for p in found[k] if fits(p)]
    out = [("marker", *every[i]) for i in rng.permutation(len(every))[:markers]]
    names = sorted(found)
    valid = {k: np.argwhere(np.isfinite(grids[k]).all(2)) for k in names}
    size = np.array([len(valid[k]) for k in names])
    while spots:
        k = names[rng.choice(len(names), p=size / size.sum())]
        p = grids[k][tuple(valid[k][rng.integers(len(valid[k]))])]
        if fits(p) and (not found[k] or cKDTree(found[k]).query(p)[0] > MM):
            out.append(("unmarked place", k, p.tolist()))
            spots -= 1
    return out


def draw():
    plan = json.loads(PLAN.read_text())
    rng = np.random.default_rng(plan["seed"])
    deck = []
    for scroll, scan in plan["scrolls"].items():
        grids, found = meshes(scroll)
        for kind, name, spot in choose(
            grids, found, scan["shape"], rng, plan["markers"], plan["spots"]
        ):
            points = grids[name]
            h, w = points.shape[:2]
            maps = np.empty((h, w - 1)), np.empty((h - 1, w))
            axis, a, b = edge(
                "clean spot" if kind != "marker" else kind, points, maps, spot, rng
            )
            saved = ROOT / f"drawn/{len(deck)}.png"
            if not saved.exists():
                saved.parent.mkdir(exist_ok=True)
                ct = scan["ct"], tuple(scan["shape"])
                picture(section(points, axis, a, b, None, ct)).save(saved)
            deck.append(
                (
                    {
                        "scroll": scroll,
                        "kind": kind,
                        "mesh": name,
                        "axis": axis,
                        "edge": [list(map(int, a)), list(map(int, b))],
                    },
                    Image.open(saved),
                )
            )
    deck = [deck[i] for i in rng.permutation(len(deck))]
    (ROOT / "key.json").write_text(json.dumps([k for k, _ in deck]) + "\n")
    w, h, each = WIDE * SCALE, HIGH * SCALE, COLUMNS * ROWS
    for s in range(0, len(deck), each):
        sheet = Image.new("RGB", (COLUMNS * (w + 16) + 16, ROWS * (h + 40) + 8), DARK)
        pen = ImageDraw.Draw(sheet)
        for k, (_, image) in enumerate(deck[s : s + each]):
            x, y = 16 + (k % COLUMNS) * (w + 16), 8 + (k // COLUMNS) * (h + 40)
            pen.text((x, y), f"{s + k + 1}", fill=LIGHT, font_size=24)
            sheet.paste(image, (x, y + 30))
        sheet.save(ROOT / f"sheet-{s // each + 1:02}.png")
    print(len(deck), "pictures")


def score(files):
    plan = json.loads(PLAN.read_text())
    key = json.loads((ROOT / "key.json").read_text())
    answers = {Path(f).stem: json.loads(Path(f).read_text()) for f in files}
    table = {}
    for i, row in enumerate(key, 1):
        cell = table.setdefault(row["scroll"], {}).setdefault(
            row["kind"],
            {"pictures": 0, "both yes": 0, **{f"{r} yes": 0 for r in answers}},
        )
        said = [a[str(i)] == "yes" for a in answers.values()]
        cell["pictures"] += 1
        cell["both yes"] += all(said)
        for r, yes in zip(answers, said):
            cell[f"{r} yes"] += yes
    for row in table.values():
        m, s = row["marker"], row["unmarked place"]
        row["pass"] = bool(
            m["both yes"] >= plan["pass"]["markers_both_yes"] * m["pictures"]
            and max(s[f"{r} yes"] for r in answers)
            <= plan["pass"]["spots_yes_by_either"]
        )
    result = {
        "protocol_sha256": digest(PLAN),
        "answers_sha256": {Path(f).stem: digest(Path(f)) for f in files},
        "scrolls": table,
        "cases": [
            {**r, **{k: a[str(i)] for k, a in answers.items()}}
            for i, r in enumerate(key, 1)
        ],
    }
    Path("results/precision.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(table, indent=1))


if __name__ == "__main__":
    draw() if sys.argv[1] == "draw" else score(sys.argv[2:])
