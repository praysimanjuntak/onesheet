"""Extract frozen features on Halo and evaluate Shift against stock on Bench full."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from bench import ROOT
from bench_precision import verify
from halo import MANIFEST, load, window
from rescue_v3 import validate_pair
from shift import HEADS, HOME, PLAN, moments, refit
from sources import digest
from v3_reader import network, predict_views, tensor, transform


def training():
    verify(MANIFEST, PLAN["halo_manifest"])
    for sid in json.loads(MANIFEST.read_text())["segments"]:
        d = load(sid)
        targets = np.stack([d[k] for k in PLAN["methods"][:2]], axis=1)
        validate_pair(d["ct"][d["tiles"][:, 1, 1]], targets)
        for i, (pos, labels) in enumerate(zip(d["origin_yx"], targets, strict=True)):
            yield sid, pos, window(d, i), labels


@torch.inference_mode()
def extract(model, base, device, seed):
    rng = np.random.default_rng(seed)
    weight = torch.cat([base.weight.flatten(), base.bias]).cpu().numpy()
    rows = []
    for sid, pos, ct, labels in training():
        aug = int(rng.integers(8))
        image = transform(tensor(ct, device), aug)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            f = model(image)[0, :, 128:256, 128:256]
        masks = transform(torch.from_numpy(labels), aug).numpy()
        gram, rhs = moments(f.float().cpu().numpy(), masks, weight)
        rows.append((sid, pos, aug, gram, rhs))
    if len(rows) != 341:
        raise ValueError("incomplete Halo population")
    sid, pos, aug, gram, rhs = zip(*rows, strict=True)
    path = HOME / f"moments-{seed}.npz"
    np.savez_compressed(
        path,
        sid=sid,
        origin_yx=pos,
        transform=aug,
        base=weight,
        checkpoint=PLAN["argus"],
        gram=gram,
        rhs=rhs,
    )
    print("Training centers", seed, len(sid), digest(path), flush=True)
    return digest(path)


def evaluation():
    verify(ROOT / "cases.json", PLAN["bench_manifest"])
    cases = json.loads((ROOT / "cases.json").read_text())
    test = HOME / "test"
    test.mkdir(exist_ok=True, parents=True)
    for c in cases:
        for part, suffix, key in [
            ("ct", ".npy", "ct_sha256"),
            ("labels", "-labels.npy", "label_sha256"),
        ]:
            src = ROOT / part / (c["sid"] + ".npy")
            path = test / (c["sid"] + suffix)
            if not path.exists():
                path.hardlink_to(src)
            verify(path, c[key])
    (test / "cases.json").write_text(json.dumps(cases) + "\n")
    return test, cases


def main(args):
    if args.action == "check":
        verify(args.base, PLAN["argus"])
        count = sum(1 for _ in training())
        _, cases = evaluation()
        print("Ready:", count, "training centers;", len(cases), "evaluation windows")
        return
    device = args.device
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            (6144 << 20) / torch.cuda.get_device_properties(0).total_memory
        )
    encoder, decoder = network(args.base, device, PLAN["argus"])
    features = torch.nn.Sequential(encoder, decoder[0]).eval()
    base = decoder[1]
    HOME.mkdir(parents=True, exist_ok=True)
    pinned = {
        "protocol": digest(Path(__file__).with_name("shift_protocol.json")),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "device": device,
    }
    if args.action == "run":
        for seed in PLAN["seeds"]:
            pinned[str(seed)] = extract(features, base, device, seed)
        refit()
    pinned["heads"] = digest(HEADS)
    readers = {"stock": base}
    with torch.no_grad(), np.load(HEADS) as d:
        for key, values in d.items():
            reader = copy.deepcopy(base)
            reader.weight.copy_(torch.from_numpy(values[:-1]).reshape_as(reader.weight))
            reader.bias.copy_(torch.from_numpy(values[-1:]))
            readers[key] = reader
    test, cases = evaluation()
    predict_views(features, readers, device, HOME / "maps", test, [0])
    pinned["stock"] = {
        c["sid"]: digest(HOME / "maps" / (c["sid"] + "-stock.npy")) for c in cases
    }
    pinned["matches_bench"] = all(
        pinned["stock"][c["sid"]] == c["argus_sha256"] for c in cases
    )
    Path("results/shift-fit.json").write_text(json.dumps(pinned, indent=2) + "\n")
    print("Stock hashes match:", pinned["matches_bench"], flush=True)
    if device == "cuda":
        print(
            "Peak reserved MiB", torch.cuda.max_memory_reserved() // 2**20, flush=True
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["check", "run", "predict"])
    cli.add_argument("--base", type=Path, default=Path("models/argus-v3.pth"))
    cli.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    main(cli.parse_args())
