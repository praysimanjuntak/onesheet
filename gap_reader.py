"""OneSheet v0.7 gap reader: per seed, one pretrained CPU U-Net and four arms.

`train` pretrains reader.Reader on 48-cubed crops of the 327 public training
cubes, saves it, then fine-tunes every arm from that file on one shared schedule
of cells and augmentations. `predict` scores both endpoints of every Duet pair
with all twelve nets from the same 48-cubed crop of its 32-cubed cell. Inputs:
the target file, verified public CT blocks and, to predict, the saved weights.
"""

import argparse
import hashlib
import time
from functools import partial

import numpy as np
import torch
from torch.nn import functional as F

from ct_boxes import assemble, coords
from duet import SCROLLS
from gap_data import HOME, PLAN, PROTOCOL, TARGETS, block, evaluation, load, training
from pack import write_json
from reader import Reader, query
from score import OUT
from sources import digest

CROP, CELL = PLAN["crop"], PLAN["cell"]
GRID = 128 // CELL  # cells per block axis
EXTRA = {arm: i for i, arm in enumerate(PLAN["arms"][1:])}
REPORT = 250
# Larger CPU batches are no faster per crop and cost ~90 MiB each in conv buffers.
BATCH = 2


def groups(site_indices, voxel_zyx):
    """Cell key per row, site * 64 + raveled local voxel // 32, and the ascending
    rows of each non-empty cell."""
    cell = np.ravel_multi_index((np.asarray(voxel_zyx) // CELL).T, (GRID,) * 3)
    key = np.asarray(site_indices, np.int64) * GRID**3 + cell
    order = np.argsort(key, kind="stable")
    cells, starts = np.unique(key[order], return_index=True)
    return key, dict(zip(cells.tolist(), np.split(order, starts[1:])))


def crop_origin(key):
    """Low ZYX corner in its block of a cell's 48-cube, clamped without padding."""
    cell = np.array(np.unravel_index(key % GRID**3, (GRID,) * 3))
    return np.clip(cell * CELL - (CROP - CELL) // 2, 0, 128 - CROP)


def sha256(arrays):
    """Digest of the raw bytes of arrays or CPU tensors, in order."""
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a))
    return h.hexdigest()


def schedule(seed, first, second, steps):
    """Per step, cell keys drawn uniformly from `first` and from `second`, then
    flips of Z, Y, X and a Y/X transpose for the batch, each with p = 0.5."""
    rng = np.random.default_rng(seed)
    cells = np.stack([rng.choice(first, steps), rng.choice(second, steps)], 1)
    return cells, rng.random((steps, 4)) < 0.5


def restore(name):
    """The Reader saved as HOME/<name>.pt."""
    net = Reader()
    net.load_state_dict(
        torch.load(HOME / f"{name}.pt", map_location="cpu", weights_only=True)
    )
    return net


def fit(net, name, lr, plan, cell):
    """Fresh constant-rate AdamW over a fixed schedule; saves HOME/<name>.pt.

    cell(key) gives a cell's uint8 crop, its supervised voxel centres as local
    XYZ [1, K, 3] and their codes: 0 blank, 1 ink, 2 extra negative.
    """
    initial = sha256(net.state_dict().values())
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    seen, log, total, clock = np.zeros(3, np.int64), [], 0.0, time.monotonic()
    for step, (pair, turn) in enumerate(zip(*plan), 1):
        crops, xyz, codes = zip(*map(cell, pair.tolist()))
        dims = (np.flatnonzero(turn[:3]) + 2).tolist()
        x = torch.from_numpy(np.stack(crops)).unsqueeze(1)
        if dims:
            x = x.flip(dims)
        field = net(x.transpose(3, 4) if turn[3] else x)
        # Undo the transforms so each crop is sampled in its own block axes.
        if turn[3]:
            field = field.transpose(3, 4)
        if dims:
            field = field.flip(dims)
        s = torch.cat([query(field[i : i + 1], p)[0] for i, p in enumerate(xyz)])
        code = np.concatenate(codes)
        ink = torch.from_numpy(code == 1)
        loss = (F.softplus(-s[ink]).mean() + F.softplus(s[~ink]).mean()) / 2
        opt.zero_grad()
        loss.backward()
        opt.step()
        seen += np.bincount(code, minlength=3)
        total += loss.item()
        if step % REPORT == 0 or step == len(plan[0]):
            mean = total / (step - (log[-1]["step"] if log else 0))
            if not np.isfinite(mean):
                raise ValueError(f"{name}: non-finite loss")
            seconds = round(time.monotonic() - clock, 1)
            log.append({"step": step, "loss": mean, "seconds": seconds})
            print(name, step, f"{mean:.4f}", f"{seconds:.0f} s", flush=True)
            total = 0.0
    path = HOME / f"{name}.pt"
    torch.save(net.state_dict(), path)
    return {
        "schedule_sha256": sha256(plan),
        "initial_sha256": initial,
        "sha256": digest(path),
        "seen": dict(zip(("negative", "positive", "extra"), seen.tolist())),
        "loss": log,
    }


def train():
    specs, d = training(), load()  # load() checks the site order against training()
    sites = np.arange(len(specs))
    point_key, points = groups(np.repeat(sites, np.diff(d["offsets"])), d["voxel_zyx"])
    triple_key, triples = groups(
        np.repeat(sites, np.diff(d["extra_offsets"])), d["extra_voxel_zyx"][:, 0]
    )
    ink = d["ink"].astype(bool)
    pos, neg = point_key[ink], point_key[~ink]
    mixed = np.intersect1d(pos, neg)
    blocks = [block(spec) for spec in specs.values()]  # verified once, never copied
    print(
        f"{len(ink)} points, {len(triple_key)} triples, {len(mixed)} mixed cells",
        flush=True,
    )

    def cell(key, extra=None):
        rows = points.get(key, [])
        zyx, code = d["voxel_zyx"][rows], d["ink"][rows]
        if extra is not None and key in triples:
            t = triples[key]
            zyx = np.concatenate((zyx, d["extra_voxel_zyx"][t, extra]))
            code = np.concatenate((code, np.full(len(t), 2, np.uint8)))
        origin = crop_origin(key)
        z, y, x = origin
        crop = blocks[key // GRID**3][z : z + CROP, y : y + CROP, x : x + CROP]
        local = np.subtract(zyx[:, ::-1], origin[::-1], dtype="f4")
        return crop, torch.from_numpy(local)[None], code

    runs = []
    for seed in PLAN["seeds"]:
        torch.manual_seed(seed)
        plan = schedule(seed, pos, neg, PLAN["pretrain_steps"])
        base = Reader()
        run = fit(base, f"pretrain-{seed}", PLAN["pretrain_lr"], plan, cell)
        runs.append({"arm": "pretrain", "seed": seed, "schedule_seed": seed, **run})
        # One fine-tuning schedule per seed, shared by every arm.
        plan = schedule(seed + 10000, triple_key, mixed, PLAN["finetune_steps"])
        for arm in PLAN["arms"]:
            run = fit(
                restore(f"pretrain-{seed}"),
                f"{arm}-{seed}",
                PLAN["finetune_lr"],
                plan,
                partial(cell, extra=EXTRA.get(arm)),
            )
            runs.append(
                {"arm": arm, "seed": seed, "schedule_seed": seed + 10000, **run}
            )
    write_json(
        OUT / "gap-fit.json",
        {
            "protocol_sha256": digest(PROTOCOL),
            "inputs_sha256": {
                TARGETS.name: digest(TARGETS),
                # block() checks each digest; this pins the list in site order.
                "ct_blocks": hashlib.sha256(
                    "\n".join(s["ct_sha256"] for s in specs.values()).encode()
                ).hexdigest(),
            },
            "points": len(ink),
            "ink": int(ink.sum()),
            "triples": len(triple_key),
            "mixed_cells": len(mixed),
            "crop": CROP,
            "steps": {
                "pretrain": PLAN["pretrain_steps"],
                "finetune": PLAN["finetune_steps"],
            },
            "optimizer": f"fresh AdamW per phase, constant lr {PLAN['pretrain_lr']} "
            f"then {PLAN['finetune_lr']}, weight decay 0.01",
            "loss": "half mean softplus(-ink) plus half mean softplus(blank and arm "
            "extras), pooled over both crops; repeated cells count twice",
            "schedule": {
                "pretrain": "default_rng(seed): cells of a random ink point and of "
                "a random blank point",
                "finetune": "default_rng(seed + 10000), shared by all arms: cell of "
                "a random triple and a random mixed cell",
                "transforms": "per batch: flip Z, Y, X and transpose Y/X, each "
                "p = 0.5, undone on logits before sampling",
                "sha256": "int64 cell keys, site * 64 + raveled local voxel // 32, "
                "(steps, 2), then bool transforms (steps, 4)",
            },
            "parameters": sum(p.numel() for p in base.parameters()),
            "torch": torch.__version__,
            "threads": torch.get_num_threads(),
            "runs": runs,
        },
    )


def batches(cells, specs):
    """Uint8 [B, 1, 48, 48, 48] crops of BATCH cells at a time; each CT block is
    verified once and dropped after its last cell."""
    last = {k: j for j, (_, box) in enumerate(cells) for k in coords(box)}
    live = {}
    for start in range(0, len(cells), BATCH):
        part = cells[start : start + BATCH]
        for k in {k for _, box in part for k in coords(box)} - live.keys():
            live[k] = block(specs[k])
        ct = np.stack([assemble(box, live.get) for _, box in part])
        yield part, torch.from_numpy(ct).unsqueeze(1)
        live = {k: v for k, v in live.items() if last[k] >= start + BATCH}


def predict():
    keys = [f"{arm}-{seed}" for seed in PLAN["seeds"] for arm in PLAN["arms"]]
    nets = [restore(key).eval() for key in keys]
    for obj in SCROLLS:
        centres, cells, specs = evaluation(obj)
        flat = centres.reshape(-1, 3)
        out = np.full((len(nets), len(flat)), np.nan, "f4")
        print(obj, len(cells), "cells,", len(specs), "CT blocks", flush=True)
        clock = time.monotonic()
        with torch.inference_mode():
            for n, (part, x) in enumerate(batches(cells, specs), 1):
                # Rounded endpoints as local XYZ in their cell's 48-cube.
                xyz = [
                    torch.from_numpy((flat[ids] - lo)[:, ::-1].astype("f4"))[None]
                    for ids, (lo, _) in part
                ]
                for row, net in zip(out, nets):
                    field = net(x)
                    for i, ((ids, _), p) in enumerate(zip(part, xyz)):
                        row[ids] = query(field[i : i + 1], p)[0].numpy()
                if n % REPORT == 0:
                    seconds = time.monotonic() - clock
                    print(obj, n * BATCH, "cells", f"{seconds:.0f} s", flush=True)
        if not np.isfinite(out).all():
            raise ValueError(f"missing or nonfinite logits for {obj}")
        np.savez_compressed(
            HOME / f"{obj}-logits.npz",
            **{key: row.reshape(-1, 2) for key, row in zip(keys, out)},
        )
        print(obj, len(centres), "pairs scored by", *keys, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "predict"))
    mode = parser.parse_args().mode
    torch.set_num_threads(2)
    (train if mode == "train" else predict)()


if __name__ == "__main__":
    main()
