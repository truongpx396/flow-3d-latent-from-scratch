"""Build the data pack "finetune-sample": objects of one kind for chapter 21 (T218).

    uv run --group geometry python tools/packs/finetune_sample.py --count 6     # try it first
    uv run --group geometry python tools/packs/finetune_sample.py --workers 8   # all of them

It takes one kind of furniture from ABO, all under CC BY 4.0, and prepares it like
`build_pack.py`. About 1 in 10 objects is held out. A stopped run continues where it was.
Nothing is published. The owner checks licenses and credits first.
"""

import argparse
import concurrent.futures as futures
import multiprocessing
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools/packs")]

from abo import furniture  # noqa: E402
from build_pack import TEST_SHARE, drop_copies, job, write_lists  # noqa: E402

from flow3d.data.split import lucky_number  # noqa: E402


def main() -> int:
    """Prepare all objects of one kind, then write the lists."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--kind", default="lamp", help="a group of tools/packs/abo.py")
    parser.add_argument("--lists", type=Path, default=ROOT / "downloads/packs/abo")
    parser.add_argument("--out", type=Path, default=ROOT / "downloads/finetune-sample")
    parser.add_argument("--count", type=int, help="only the first objects (default: all)")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    shapes = args.out / "shapes"
    shapes.mkdir(parents=True, exist_ok=True)
    rows = [r for r in furniture(args.lists) if r["group"] == args.kind][: args.count]
    todo = [r for r in rows if not (shapes / f"{r['id']}.safetensors").exists()]
    failed = {}
    fresh = multiprocessing.get_context("spawn")
    with futures.ProcessPoolExecutor(args.workers, mp_context=fresh) as pool:
        jobs = [pool.submit(job, r, shapes / f"{r['id']}.safetensors") for r in todo]
        for done in futures.as_completed(jobs):
            name, problem = done.result()
            if problem:
                failed[name] = problem
                print(f"  {name}: {problem}")
    for row in rows:
        split = "test" if lucky_number("split " + row["id"]) < TEST_SHARE else "train"
        row |= {"kept": row["id"] not in failed, "reason": failed.get(row["id"], "")}
        row["split"] = split
    copies = drop_copies(rows, shapes)
    write_lists(rows, args.out)
    kept = [r for r in rows if r["kept"]]
    held_out = sum(r["split"] == "test" for r in kept)
    size = sum((shapes / f"{r['id']}.safetensors").stat().st_size for r in kept)
    print(f"{len(rows)} objects: {len(kept)} kept, {len(failed)} failed, {copies} copies")
    print(f"{len(kept) - held_out} to learn from, {held_out} held out, {size / 1e6:.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
