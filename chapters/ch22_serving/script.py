"""GENERATED from chapters/ch22_serving/main.py (cells tagged `script`): edit main.py, not this file.

Run: python script.py --config configs/smoke.toml
"""

import argparse
from pathlib import Path

from flow3d.core.pipeline import open_run
from flow3d.serve.demo import Maker


def main(argv: list[str] | None = None) -> Path:
    """Turn one photo into a .glb file."""
    parser = argparse.ArgumentParser(description="From one photo to one 3D file")
    parser.add_argument("--run", type=Path, required=True, help="a finished run folder")
    parser.add_argument("--photo", type=Path, required=True, help="a picture file")
    parser.add_argument("--out", type=Path, help="where the file goes")
    parser.add_argument("--seed", type=int, default=0, help="another seed gives another shape")
    parser.add_argument("--small-memory", action="store_true", help="one network at a time")
    args = parser.parse_args(argv)
    made = Maker(open_run(args.run), args.small_memory)(args.photo.read_bytes(), args.seed)
    out = args.out or args.photo.with_suffix(".glb")
    out.write_bytes(made["file"])
    print(f"written: {out} ({made['triangles']:,} triangles, {made['seconds']:.1f} s)")
    print(made["warning"] or "This photo looks like the objects that the model knows.")
    return out


if __name__ == "__main__":
    main()
