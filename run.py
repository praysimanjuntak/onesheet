"""Run a checkout workflow by filename, with the same imports as the standalone kits."""

import runpy
import sys
from pathlib import Path


def main():
    folders = sorted(
        p for p in Path("src").iterdir() if p.is_dir() and not p.name.startswith("_")
    )
    if len(sys.argv) == 1 or sys.argv[1] in ("-h", "--help"):
        print("Usage: uv run run.py SCRIPT.py [ARGS...]  (from the repository root)")
        for folder in folders:
            print(
                f"{folder.name}: {', '.join(sorted(p.name for p in folder.glob('*.py')))}"
            )
        return
    name = sys.argv.pop(1)
    paths = [p for folder in folders for p in folder.glob("*.py") if p.name == name]
    if len(paths) != 1:
        raise SystemExit(f"Expected one workflow named {name!r}; see run.py --help")
    sys.path[:0] = [str(p.resolve()) for p in folders]
    runpy.run_path(str(paths[0]), run_name="__main__")


if __name__ == "__main__":
    main()
