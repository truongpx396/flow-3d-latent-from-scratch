"""Add fine distance bands to a data pack (T153).

    python tools/packs/add_bands.py PACK --grid 256             # a pack of your own
    uv run --group geometry python tools/packs/add_bands.py downloads/furniture-baseline --fetch

The first form reads the clean meshes that `flow3d data --pack` has saved. The second one fetches
the original files again, because the furniture pack does not keep them. A stopped run continues
where it was. Nothing is published.

Every object becomes one file `bands-256/NAME.safetensors`: the places of the bricks that touch the
surface, and 64 distances for each, as whole numbers from -127 to 127. Chapter 13 explains bands.
"""

import argparse
import concurrent.futures as futures
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools/packs")]

from flow3d.core.conventions import read_mesh  # noqa: E402
from flow3d.data.bands import save_band  # noqa: E402
from flow3d.data.clean import distance_grid  # noqa: E402
from flow3d.models.sparse.band import BRICK, band_of  # noqa: E402
from flow3d.models.sparse.tensor import Sparse  # noqa: E402


def from_pack(pack: Path, name: str, grid: int) -> Sparse:
    """The band of a clean mesh in the pack."""
    return band_of(distance_grid(read_mesh(pack / "clean" / f"{name}.glb"), grid)[None])


def from_web(address: str, grid: int) -> Sparse:
    """The band of an original file, measured like the pack itself (see `build_pack.py`)."""
    import numpy as np

    from dev.trials.data import distance_band, read_parts

    parts = read_parts(address)
    shift = np.cumsum([0] + [len(p.vertices) for p in parts])
    vertices = np.concatenate([p.vertices for p in parts])
    faces = np.concatenate([p.faces + s for p, s in zip(parts, shift, strict=False)])
    cells, values = distance_band(vertices, faces, grid)  # blocks of 8 x 8 x 8 cells
    corner = torch.cartesian_prod(*[torch.arange(2)] * 3)
    places = (2 * cells[:, None].long() + corner).reshape(-1, 3)
    cut = values.view(-1, 2, 4, 2, 4, 2, 4).permute(0, 1, 3, 5, 2, 4, 6).reshape(-1, 64)
    keep = (cut.abs().float() / 127 * 4 < 1).any(dim=1)  # the same rule as `band_of`
    places = torch.nn.functional.pad(places[keep], (1, 0))
    return Sparse.of(places, cut[keep] / 127, grid // BRICK, 1)


def addresses(lists: Path) -> dict[str, str]:
    """Where the original file of each object is, from the lists of `abo.py` and `objaverse.py`."""
    from build_pack import ABO, OBJAVERSE, wanted

    rows = wanted(lists, None)
    return {r["id"]: (ABO if r["creator"] == "Amazon.com" else OBJAVERSE) + r["path"] for r in rows}


def job(pack: Path, name: str, grid: int, address: str | None) -> tuple[str, str]:
    """One object. Returns its name, and what went wrong."""
    torch.set_num_threads(1)
    out = pack / f"bands-{grid}" / f"{name}.safetensors"
    try:
        band = from_web(address, grid) if address else from_pack(pack, name, grid)
        partial = out.with_suffix(".partial")
        save_band(partial, band)
        os.replace(partial, out)
    except Exception as problem:  # one bad file must not stop the others
        return name, f"{type(problem).__name__}: {problem}"
    return name, ""


def main(argv: list[str] | None = None) -> int:
    """Add the bands of all objects that do not have them yet."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("pack", type=Path)
    parser.add_argument("--grid", type=int, default=256, help="cells per side")
    parser.add_argument("--fetch", action="store_true", help="read the original files again")
    parser.add_argument("--lists", type=Path, default=ROOT / "downloads/packs", help="for --fetch")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args(argv)
    if not (args.pack / "report.json").exists():
        parser.error(f"{args.pack} is not a data pack: it has no report.json")
    if args.grid % (2 * BRICK) or args.grid < 32:
        parser.error(f"--grid must be a multiple of {2 * BRICK}, and at least 32")
    report = json.loads((args.pack / "report.json").read_text(encoding="utf-8"))
    kept = [r["id"] for r in report["shapes"] if r["kept"]]
    known = addresses(args.lists) if args.fetch else {}
    folder = args.pack / f"bands-{args.grid}"
    todo = [name for name in kept if not (folder / f"{name}.safetensors").exists()]
    print(f"{len(kept)} objects, {len(kept) - len(todo)} done already")
    start, failed = time.time(), []
    context = multiprocessing.get_context("spawn")
    with futures.ProcessPoolExecutor(min(args.workers, len(todo) or 1), context) as pool:
        jobs = [pool.submit(job, args.pack, name, args.grid, known.get(name)) for name in todo]
        for done in futures.as_completed(jobs):
            name, problem = done.result()
            if problem:
                failed.append(name)
                print(f"  {name}: {problem}")
    size = sum(f.stat().st_size for f in folder.glob("*.safetensors")) / 1e6
    print(f"{len(todo) - len(failed)} bands in {time.time() - start:.0f} s")
    print(f"{folder}: {size:.1f} MB")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
