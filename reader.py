"""Small mesh-free 3D U-Net. All arms see the same blocks, labels and augmentations."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DATA = Path("data")
ARMS = ("band", "surface", "paired")


def layer(cin, cout, stride=1):
    return nn.Sequential(
        nn.Conv3d(cin, cout, 3, padding=1, stride=stride, bias=False),
        nn.BatchNorm3d(cout),
        nn.SiLU(),
    )


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(1, 16, 4, stride=2, padding=1), nn.SiLU(), layer(16, 16)
        )
        self.middle = nn.Sequential(layer(16, 24, 2), layer(24, 24))
        self.bottom = nn.Sequential(layer(24, 48, 2), layer(48, 48), layer(48, 32))
        self.up = nn.Sequential(layer(56, 24), layer(24, 16))
        self.output = nn.Sequential(layer(32, 16), nn.Conv3d(16, 1, 1))

    def forward(self, ct):
        x = self.stem((ct.float() - 96) / 40)
        m = self.middle(x)
        y = self.bottom(m)
        z = self.up(torch.cat((m, F.interpolate(y, scale_factor=2)), 1))
        return self.output(torch.cat((x, F.interpolate(z, scale_factor=2)), 1))


def load_ct(obj, idx):
    path = DATA / "ct" / obj / ("_".join(map(str, idx)) + ".bin")
    return np.fromfile(path, "u1").reshape(128, 128, 128)


def field(model, ct, device):
    with torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        logits = model(ct)
    return logits.float()


def query(logits, xyz):
    # The stride-two lattice is centered at 2*i + 0.5 in the raw crop.
    grid = ((xyz + 0.5) / logits.shape[-1] - 1).view(len(xyz), 1, 1, -1, 3)
    return F.grid_sample(logits, grid, align_corners=False, padding_mode="border").view(
        len(xyz), -1
    )


def target_set(site, arm):
    with np.load(DATA / "points" / (site["site"] + ".npz")) as f:
        y = f["y"]
        centres = f["source"] if arm == "band" else f["xyz"]
        normal = f["normal"]
        ij = f["pairs"]
        # Wider matches can have intervening paper. Weight only closer pairs
        # for training; score all of them and the narrow stratum separately.
        delta = f["xyz"][ij[:, 0]] - f["xyz"][ij[:, 1]]
        paired = ij[(y[ij].sum(1) == 1) & (np.linalg.norm(delta, axis=1) <= 22)]
    # Positive first, negative second, regardless of which surface was first.
    paired = paired[
        np.arange(len(paired))[:, None], np.argsort(-y[paired].astype(int), axis=1)
    ]
    classes = [np.flatnonzero(y == value) for value in (1, 0)]
    return centres, normal, classes, paired


def sample_targets(target, arm, rng):
    centres, normal, (pos, neg), paired = target
    # The same random ordinary pairs provide a control for the ranking loss.
    a, b = rng.choice(pos, 512), rng.choice(neg, 512)
    if len(paired) >= 4:
        chosen = rng.integers(len(paired), size=128)
        if arm == "paired":
            a[:128], b[:128] = paired[chosen].T
    idx = np.stack([a, b]).ravel()
    return (
        centres[idx, None]
        + normal[idx, None] * np.array([-1, 0, 1], dtype="f4")[None, :, None]
    )


def train(args, device):
    rows = json.loads((DATA / "points/sites.json").read_text())
    sites = [s for s in rows if s["split"] == "train"]
    ct = np.stack([load_ct(s["scroll"], s["index"]) for s in sites])
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    for arm in args.arms:
        torch.manual_seed(args.seed)
        rng = np.random.default_rng(args.seed)
        targets = [target_set(s, arm) for s in sites]
        model = Reader().to(device, memory_format=torch.channels_last_3d)
        opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
        start = time.monotonic()
        total = torch.zeros((), device=device)
        report = []
        for step in range(1, args.steps + 1):
            lr = (
                0.002
                * min(1, step / 60)
                * (0.1 + 0.9 * (1 + math.cos(math.pi * step / args.steps)) / 2)
            )
            opt.param_groups[0]["lr"] = lr
            ids = rng.choice(len(sites), 2, replace=False)
            x = torch.from_numpy(ct[ids]).unsqueeze(1).to(device)
            pts = np.stack([sample_targets(targets[i], arm, rng) for i in ids])
            pts = torch.from_numpy(pts).to(device)
            flip = [ax for ax in (2, 3, 4) if rng.random() < 0.5]
            transpose = bool(rng.integers(2))
            x = x.flip(flip)
            if transpose:
                x = x.transpose(3, 4)
            logits = field(model, x, device)
            if transpose:
                logits = logits.transpose(3, 4)
            logits = logits.flip(flip)
            scores = query(logits, pts).reshape(2, 2, 512, 3)
            pos, neg = scores.unbind(1)
            bce = (F.softplus(-pos).mean() + F.softplus(neg).mean()) / 2
            rank = F.softplus((neg[:, :128] - pos[:, :128]).mean(-1)).mean()
            loss = bce + 0.25 * rank
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.detach()
            if step in (1, args.steps) or step % 200 == 0:
                value = total.item() / (step - (report[-1]["step"] if report else 0))
                if not math.isfinite(value):
                    raise ValueError("non-finite loss")
                peak = (
                    torch.cuda.max_memory_reserved() // 2**20
                    if device.type == "cuda"
                    else 0
                )
                report.append(
                    {
                        "step": step,
                        "loss": value,
                        "seconds": time.monotonic() - start,
                        "reserved_mib": peak,
                    }
                )
                print(
                    arm,
                    step,
                    f"{value:.4f}",
                    round(report[-1]["seconds"], 1),
                    "s",
                    peak,
                    "MiB reserved",
                    flush=True,
                )
                total.zero_()
        base = out / f"{arm}-{args.seed}"
        torch.save(model.state_dict(), base.with_suffix(".pt"))
        meta = {
            "arm": arm,
            "seed": args.seed,
            "steps": args.steps,
            "torch": str(torch.__version__),
            "n_params": sum(p.numel() for p in model.parameters()),
            "log": report,
        }
        base.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")


def read_model(path, device):
    model = Reader()
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return model.eval().to(device, memory_format=torch.channels_last_3d)


@torch.inference_mode()
def infer(path, ct, device):
    model = read_model(path, device)
    x = torch.from_numpy(ct).to(device).view(1, 1, 128, 128, 128)
    logits = field(model, x, device)
    return (
        F.interpolate(logits, size=128, mode="trilinear", align_corners=False)
        .sigmoid()[0, 0]
        .cpu()
        .numpy()
    )


@torch.inference_mode()
def predict(args, device):
    sites = json.loads((DATA / "points/sites.json").read_text())
    cases = json.loads((DATA / "controls/index.json").read_text())
    for arm in args.arms:
        name = f"{arm}-{args.seed}"
        model = read_model(args.out / (name + ".pt"), device)
        out = args.out / name
        out.mkdir(exist_ok=True)

        def values(obj, key, coords, model=model):
            x = torch.from_numpy(load_ct(obj, key)).view(1, 1, 128, 128, 128).to(device)
            z = field(model, x, device)
            return (
                query(z, torch.from_numpy(coords).unsqueeze(0).to(device))[0]
                .cpu()
                .numpy()
            )

        test = {}
        for row in sites:
            if row["split"] == "test":
                with np.load(DATA / "points" / (row["site"] + ".npz")) as d:
                    test[row["site"]] = values(row["scroll"], row["index"], d["xyz"])
        np.savez(out / "heldout.npz", **test)
        for case in cases:
            key = case["segment"]
            with np.load(DATA / "controls" / (key + ".npz")) as d:
                xyz = d["xyz"]
                normal = d["normal"]
            ids, chunks = np.unique(
                xyz[:, ::-1].astype(int) // 128, axis=0, return_inverse=True
            )
            result = np.empty((len(xyz), 5), "f4")
            for j, idx in enumerate(ids):
                m = chunks == j
                local = xyz[m] - idx[::-1].astype("f4") * 128
                slab = (
                    local[:, None]
                    + normal[m, None] * np.arange(-2, 3, dtype="f4")[None, :, None]
                )
                result[m] = values(case["scroll"], idx, slab).reshape(-1, 5)
            np.save(out / (key + ".npy"), result)
        print(
            name,
            "scored",
            len(test),
            "held-out blocks and",
            len(cases),
            "transfer strips",
            flush=True,
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["train", "predict", "infer"])
    cli.add_argument("--steps", type=int, default=1800)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    cli.add_argument("--out", type=Path, default=DATA / "experiment")
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cli.add_argument("--checkpoint", type=Path)
    cli.add_argument("--cube", type=Path, help="128 x 128 x 128 uint8 .npy, zyx order")
    args = cli.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        limit = 1900 * 2**20 / torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, limit), device)
    if args.mode == "infer":
        if args.checkpoint is None or args.cube is None:
            cli.error("infer requires --checkpoint and --cube")
        ct = np.load(args.cube)
        if ct.shape != (128,) * 3 or ct.dtype != np.uint8:
            cli.error("expected uint8 [128,128,128]")
        np.save(args.out, infer(args.checkpoint, ct, device))
    elif args.mode == "train":
        train(args, device)
    else:
        predict(args, device)


if __name__ == "__main__":
    main()
