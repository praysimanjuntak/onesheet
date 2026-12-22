"""Infer the three missing 384px controls; reuse both original v0.9 score maps."""

import json
from pathlib import Path

import torch

from bench_precision import PROTOCOL, verify
from fusion import READERS, WEIGHTS
from shift_trial import evaluation
from v3_reader import load_base, predict_views


def main():
    plan = json.loads(
        Path(__file__).with_name("fusion_native_protocol.json").read_text()
    )
    verify(WEIGHTS, plan["weights"])
    verify(Path("data/bench/cases.json"), plan["cases"])
    checkpoints = json.loads(PROTOCOL.read_text())
    verify(Path("lite_model.py"), checkpoints["model_sha256"])
    from lite_model import Local3DStem2DUNet

    test, _ = evaluation()
    torch.cuda.set_per_process_memory_fraction(
        (5120 << 20) / torch.cuda.get_device_properties(0).total_memory
    )
    for name in READERS[2:]:
        spec = checkpoints["checkpoints"][name]
        model = Local3DStem2DUNet().eval()
        model.load_state_dict(
            load_base(Path("models") / Path(spec["url"]).name, spec["sha256"])["model"],
            strict=True,
        )
        model.requires_grad_(False).cuda()
        print(name, flush=True)
        predict_views(
            model,
            {name: torch.nn.Identity()},
            "cuda",
            Path("data/native-fusion"),
            test,
            [0],
        )
        del model
    print("Peak reserved MiB", torch.cuda.max_memory_reserved() // 2**20, flush=True)


if __name__ == "__main__":
    main()
