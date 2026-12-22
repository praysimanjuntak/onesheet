"""Package the CPU transform, narrow public reader and paired evidence, never checkpoints."""

import json
from pathlib import Path

from bundle import DIST
from rescue_bundle import build
from sources import digest, fetch

# The MIT runtime subset only, verified before packaging. No training stack or weights.
VILLA = {
    "LICENSE": "87070eec603117b5365e2172999e81b08890aef91c1673383cf9779ee9c89976",
    "flow_fields.py": "c0bf0ae02781c324f6a29ec5029dc9d6f551c6e2420f216c50016047b5de3afd",
    "gap_parameterization.py": "81bd250cfc34947c0efa2076860bc89e322ea95456dc37ba3eade0a3d7071d50",
    "gap_triton.py": "59e9c7cb79979785172c67f25fe5bbbd5a5681393730fd5c6b79627d52f290fa",
    "transforms.py": "1d0c750740e49c2eda9401084e203834da70a84f6d29112c570f2b9e45a778de",
    "flow_grad_smoothing.py": "6361d60d7bd6115d2c2a60d7a88a4d73734a6bd73d48144b755894d7aef8c51e",
    "flow_triton.py": "a9a547f7798970f5f8f9209346b9b1ed03a3dbfb0bc1351b687aafd611cdcf1c",
    "geom_utils.py": "d2a969c65ddad6d5822907dac8a83d2c5ced8d496f3c392ba74c4adc325c4af6",
    "devices.py": "593520ee8723dbbef7467861eb479f39b3d90c2c1366e973765e2d5c8227c790",
    "sample_spiral.py": "021083c61ba2245c11f4ef1587b2aa8b153592f3be9c5fa80a52c82547160be3",
    "tifxyz.py": "7b43b348baab6f710143a2efefa2ed3b1e26760054859a286cf4cbc4d742ca03",
    "umbilicus.py": "07a8bd8d7b7fc0dc1947d7817e8cc7ad25a965915f6780147ce018d7c919c0ea",
    "surface_orientation.py": "fafb3e93869168892fc12a0287c949639e4260cf5e85f90e326fd767f454894f",
}


def main():
    result = json.loads(Path("results/spiral.json").read_text())
    protocol = Path("src/winding/spiral_protocol.json")
    if (
        result["protocol_sha256"] != digest(protocol)
        or not result["decision"]["passes"]
    ):
        raise ValueError("mismatched protocol or failed native parity")
    DIST.mkdir(parents=True, exist_ok=True)
    revision = json.loads(protocol.read_text())["villa"]
    root = f"https://raw.githubusercontent.com/ScrollPrize/villa/{revision}/"
    staged = [(Path("src/winding/spiral_flow.cpp"), Path("spiral_flow.cpp"))]
    for name, sha in VILLA.items():
        part = name if name == "LICENSE" else "spiral-fitting/" + name
        src = fetch(root + part, Path("data/villa") / revision / part, sha)
        staged.append((src, Path("LICENSE.villa" if name == "LICENSE" else name)))
    build(
        "onesheet-spiral",
        ["Sample a fitted spiral on CPU", "CPU spiral comparison"],
        [
            Path(name)
            for name in (
                "LICENSE",
                "pyproject.toml",
                "uv.lock",
                "sources.py",
                "fast_spiral.py",
                "spiral_slice.py",
                "spiral_bench.py",
                "spiral_protocol.json",
                "forks_protocol.json",
                "results/spiral.json",
                "results/spiral-lines.csv",
                "results/spiral-surfaces.json",
                "results/spiral-threads.json",
                "results/spiral.png",
                "test_fast_spiral.py",
                "test_spiral_direction.py",
                "test_spiral_bench.py",
            )
        ],
        staged,
    )


if __name__ == "__main__":
    main()
