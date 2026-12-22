"""Secondary surface check: both transform directions on a real PHerc0332 mesh and CT."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image, ImageDraw
from sample_spiral import get_spiral_yxs, get_theta
from scipy.ndimage import map_coordinates

from fast_spiral import fast_transform
from field_panels import DARK, GREEN, LIGHT, MUTED
from piece_panel import crossing
from sources import S3, fetch, session
from spiral_bench import RESULTS, displacement, paired_time
from spiral_slice import HOME, SOURCE, START, grid, public_fit

BLOCKS = {
    "22/22/16": "8d79a37e08d5bd04dc6f602d10fd802caa8212e0fc7434d329796e3654c04dc6",
    "29/11/12": "ffab46e811fd577c01d7e9e44f401671e7749bc875658ca5dfadff9a90ece99a",
    "33/20/21": "4802f672c59ce8146d0875ed259271f3b7e5481cc9280034cc0ea127707760cd",
}
URL = S3 + SOURCE["ct"]
SIDE = 480


def texture(grids):
    # Both methods see exactly the same CT bytes. One request per distinct 128-cube.
    rc = np.mgrid[:SIDE, :SIDE] / 20
    p = np.stack(
        [
            np.stack(
                [map_coordinates(a, rc, order=1) for a in g.transpose(2, 0, 1)], -1
            )
            for g in grids
        ]
    )
    ijk = np.rint(p.reshape(-1, 3)).astype(np.int32)
    if not ((ijk >= 0) & (ijk < (8398, 3941, 3941))).all():
        raise ValueError("surface outside CT")
    address = np.ravel_multi_index((ijk // 128).T, (66, 31, 31))
    ids = np.argsort(address)
    ordered = address[ids]
    batches = np.split(ids, np.flatnonzero(np.diff(ordered)) + 1)
    values = np.empty(len(ids), "u1")

    def sample(ix):
        key = "/".join(map(str, ijk[ix[0]] // 128))
        with session().get(URL + key, timeout=(10, 45)) as r:
            r.raise_for_status()
            cube = np.frombuffer(r.content, "u1").reshape((128,) * 3)
            values[ix] = cube[tuple((ijk[ix] % 128).T)]

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(sample, batches))
    return values.reshape(len(grids), SIDE, SIDE)


def patches(centre, pitch, arcs, stock, fast):
    q = stock(torch.tensor([centre], dtype=torch.float32))[0]
    theta, yx = get_theta(q[1:])
    fraction = float(theta) / (2 * np.pi)
    winding = round(float(yx.norm()) / pitch - fraction)
    k = round(fraction * len(arcs[winding]))
    around = torch.cat(arcs[winding - 1 : winding + 2])
    index = len(arcs[winding - 1]) + k
    row = START - 160 + round((float(q[0]) - START + 160) / 20) * 20
    queries = torch.empty(25, 25, 3)
    queries[..., 0] = row + torch.arange(-12, 13)[:, None] * 20
    queries[..., 1:] = around[index - 12 : index + 13]
    a, b = (t.inv(queries.reshape(-1, 3)) for t in (stock, fast))
    return torch.stack((a, b)).reshape(2, 25, 25, 3).numpy(), dict(
        winding=winding, centre_spiral_z=row, **displacement(a, b)
    )


@torch.inference_mode()
def sample_sites():
    default_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    model, _ = public_fit("fr20", 1)
    pitch = model.get_dr_per_winding().item()
    stock, fast = model.get_slice_to_spiral_transform(), fast_transform(model)
    query = grid(pitch, 50, 2890, 16)[:, :192].reshape(-1, 3)
    world = stock.inv(query)
    torch.set_num_threads(default_threads)
    details = {
        "threads": default_threads,
        "forward": paired_time(stock, fast, world),
        "inverse": paired_time(stock.inv, fast.inv, query),
        "sites": {},
    }
    torch.set_num_threads(1)
    arcs = get_spiral_yxs(63, pitch, 20, True, device="cpu")
    panels = {}
    for i, (key, sha) in enumerate(BLOCKS.items()):
        centre = [int(t) * 128 + 64 for t in key.split("/")]
        pair, item = patches(centre, pitch, arcs, stock, fast)
        path = fetch(URL + key, HOME / "panel" / key, sha)
        photos = texture(pair)
        item["different_samples"] = int(np.count_nonzero(photos[0] != photos[1]))
        item["total_samples"] = SIDE * SIDE
        details["sites"][key] = item
        panels[f"ct{i}"] = np.fromfile(path, "u1").reshape((128,) * 3)[64].copy()
        panels[f"mesh{i}"] = pair - np.asarray(centre)
        panels[f"surface{i}"] = photos
        print(key, item, flush=True)
    np.savez(HOME / "spiral-plates.npz", **panels)
    (RESULTS / "spiral-surfaces.json").write_text(
        json.dumps(details, indent=2, allow_nan=False) + "\n"
    )


def section(ct, zyx, colour):
    pic = (
        Image.fromarray(np.clip((ct.astype(float) - 40) * 2.3, 0, 255).astype("u1"))
        .convert("RGB")
        .resize((768, 768))
    )
    pen = ImageDraw.Draw(pic)
    for lines, _ in crossing(zyx[..., ::-1], np.ones(zyx.shape[:2], bool), 0):
        for line in lines:
            pen.line(((line + 64.5) * 6).ravel().tolist(), fill=colour, width=5)
    return pic


def draw():
    summary = json.loads((RESULTS / "spiral.json").read_text())
    detail = json.loads((RESULTS / "spiral-surfaces.json").read_text())
    chart = Image.new("RGB", (1360, 1118), DARK)
    pen = ImageDraw.Draw(chart)

    def label(x, y, message, size=21, color=LIGHT):
        pen.text((x, y), message, font_size=size, fill=color)

    speed = summary["decision"]["inverse_median_speedup"]
    label(
        25,
        15,
        f"OneSheet   /   CPU surface sampling from finished fits      {speed:.2f}x faster",
        35,
    )
    label(
        26,
        66,
        "PHerc0332   /   six checkpoints, median of paired speed ratios on 3,072 vertices   /   Apple M2, one thread, warm",
        21,
        MUTED,
    )
    for j, (name, colour) in enumerate(
        [
            ("Villa   /   surface", LIGHT),
            ("OneSheet   /   surface", GREEN),
            ("Villa   /   XY", LIGHT),
            ("OneSheet   /   XY", GREEN),
        ]
    ):
        label(128 + j * 306, 116, name, 23, colour)
    with np.load(HOME / "spiral-plates.npz") as p:
        for i, key in enumerate(BLOCKS):
            y = 154 + i * 296
            info = detail["sites"][key]
            label(18, y + 108, f"w {info['winding']}", 22)
            label(18, y + 139, f"z {int(key.split('/')[0]) * 128 + 64}", 21, MUTED)
            a = p[f"surface{i}"]
            lo, hi = np.percentile(a, [1, 99])
            gray = np.clip((a - lo) * 255 / (hi - lo), 0, 255).astype("u1")
            for j, mesh in enumerate(p[f"mesh{i}"]):
                for x, view in [
                    (128 + j * 306, Image.fromarray(gray[j])),
                    (740 + j * 306, section(p[f"ct{i}"], mesh, ["#ffbd70", GREEN][j])),
                ]:
                    chart.paste(
                        view.resize((282, 282), Image.Resampling.LANCZOS), (x, y)
                    )
    label(
        26,
        1046,
        "FR20 seed 1   /   480 px raw CT on each surface (4.61 mm nominal) and the same surface in XY (1.23 mm).",
        21,
        MUTED,
    )
    label(
        26,
        1078,
        "Matched geometry, not a new fit. No ink model. Timing excludes download, compilation and CT rendering.",
        20,
        MUTED,
    )
    chart.save(RESULTS / "spiral.png")


if __name__ == "__main__":
    sample_sites()
    draw()
