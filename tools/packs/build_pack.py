"""Build the data pack "furniture-baseline" from ABO and Objaverse (T113).

    uv run --group geometry python tools/packs/build_pack.py --per-group 3   # measure a sample
    uv run --group geometry python tools/packs/build_pack.py --workers 32    # the whole pack

Run `abo.py` and `objaverse.py` first: they write the lists. A stopped run continues where it was.
Nothing is published. The owner checks licenses and credits first (T114).

For every object the pack holds one file with these tensors:

- grid (64, 64, 64): distances at the cell centers.
- surface_points, surface_normals (16384, 3) and sharp_points (4096, 3).
- query_points (32768, 3) and query_distance (32768): half very near the surface, a quarter near,
  a quarter anywhere.
- views_webp and views_ends: 8 photos of 224 x 224 pixels with masks, compressed.

Shop models are often open sheets. So the solid is everything that cannot be reached from outside,
as in the capstone trial. Distance bands for sparse voxels follow later (T153).
"""

import argparse
import concurrent.futures as futures
import csv
import io
import json
import multiprocessing
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools/packs")]

from abo import furniture  # noqa: E402
from objaverse import OBJAVERSE  # noqa: E402

from dev.trials.data import (  # noqa: E402
    ABO,
    band_to_grid,
    cameras,
    distance_band,
    photograph,
    read_parts,
)
from flow3d.core.metrics import overlap_matrix  # noqa: E402
from flow3d.core.stages import GridField  # noqa: E402
from flow3d.core.surface import grid_to_mesh  # noqa: E402
from flow3d.data.credits import CREDIT_COLUMNS  # noqa: E402
from flow3d.data.sample import sharp_edges  # noqa: E402
from flow3d.data.split import lucky_number  # noqa: E402
from flow3d.geometry.points import sample_surface  # noqa: E402

FINE, GRID = 128, 64  # cells per side for measuring, and in the stored grid
SURFACE, SHARP, QUERY, VIEWS = 16384, 4096, 32768, 8
LIMIT_GB = 20.0
TEST_SHARE = 0.1


def solid_grid(vertices: np.ndarray, faces: np.ndarray) -> torch.Tensor:
    """Distances (128, 128, 128): exact near the surface, and close to it far away."""
    from scipy.ndimage import distance_transform_edt

    cells, band = distance_band(vertices, faces, FINE)
    if len(cells) == 0:
        raise ValueError("no surface was found")
    grid = band_to_grid(cells, band.float() / 127, FINE // 8)
    inside, edge = (grid < 0).numpy(), 3.9 / FINE  # the band ends at 4 cells
    away = distance_transform_edt(~inside) - distance_transform_edt(inside)
    away = torch.from_numpy((away - 0.5 * np.sign(away)) / FINE).float()
    return torch.where(grid.abs() < edge, grid, away)


def points_of(grid: torch.Tensor, seed: int) -> dict[str, torch.Tensor]:
    """Surface points, points on sharp edges, and places with their distance."""
    random, mesh = torch.Generator().manual_seed(seed), grid_to_mesh(grid)
    points, normals = sample_surface(mesh, SURFACE, random)
    lines = torch.as_tensor(sharp_edges(mesh, degrees=40), dtype=torch.float32)
    sharp = points[:SHARP]  # a round object has no edges
    if len(lines) >= 50:
        chosen = torch.randint(0, len(lines), (SHARP,), generator=random)
        share = torch.rand(SHARP, 1, generator=random)
        sharp = lines[chosen, 0] + share * (lines[chosen, 1] - lines[chosen, 0])
    near = points[torch.randint(0, SURFACE, (3 * QUERY // 4,), generator=random)]
    push = torch.randn(near.shape, generator=random)
    push[: QUERY // 2] *= 0.01
    push[QUERY // 2 :] *= 0.05
    anywhere = torch.rand(QUERY // 4, 3, generator=random) - 0.5
    places = torch.cat([(near + push).clamp(-0.5, 0.5), anywhere])
    out = {"surface_points": points, "surface_normals": normals, "sharp_points": sharp}
    distance = GridField(grid[None]).distance(places[None])[0]
    return out | {"query_points": places, "query_distance": distance}


def packed_views(views: torch.Tensor) -> dict[str, torch.Tensor]:
    """Photos as WebP files, one after the other, and where each of them ends."""
    files = []
    for view in views:
        out = io.BytesIO()
        Image.fromarray(view.numpy(), "RGBA").save(out, "WEBP", quality=90)
        files.append(np.frombuffer(out.getvalue(), dtype=np.uint8))
    ends = torch.tensor(np.cumsum([len(f) for f in files]))
    return {"views_webp": torch.from_numpy(np.concatenate(files)), "views_ends": ends}


def describe(address: str, name: str) -> dict[str, torch.Tensor]:
    """All tensors of one object."""
    parts = read_parts(address)
    shift = np.cumsum([0] + [len(p.vertices) for p in parts])
    vertices = np.concatenate([p.vertices for p in parts])
    faces = np.concatenate([p.faces + s for p, s in zip(parts, shift, strict=False)])
    fine = solid_grid(vertices, faces)
    seed = int(lucky_number(name) * 2**31)
    tensors = {k: v.half() for k, v in points_of(fine, seed).items()}
    tensors["grid"] = fine.view(GRID, 2, GRID, 2, GRID, 2).mean((1, 3, 5)).half()
    return tensors | packed_views(photograph(parts, cameras(name, VIEWS))["views"])


def job(row: dict, out: Path) -> tuple[str, str]:
    """One object in its own process. Returns its id, and what went wrong."""
    try:
        base = ABO if row["creator"] == "Amazon.com" else OBJAVERSE
        tensors = {k: v.contiguous() for k, v in describe(base + row["path"], row["id"]).items()}
        partial = out.with_suffix(".partial")
        save_file(tensors, str(partial))
        os.replace(partial, out)
    except Exception as problem:  # one bad file must not stop the others
        return row["id"], f"{type(problem).__name__}: {problem}"
    return row["id"], ""


def drop_copies(rows: list[dict], shapes: Path, limit: float = 0.95) -> int:
    """Reject objects that are nearly equal to an earlier one of their group."""
    dropped = 0
    for group in sorted({r["group"] for r in rows}):
        some = [r for r in rows if r["group"] == group and r["kept"]]
        grids = [load_file(str(shapes / f"{r['id']}.safetensors"))["grid"].float() for r in some]
        if len(some) < 2:
            continue
        small = torch.stack([g.view(32, 2, 32, 2, 32, 2).mean((1, 3, 5)) for g in grids])
        same = overlap_matrix(small, small)
        for i, row in enumerate(some):
            twin = next((j for j in range(i) if some[j]["kept"] and same[i, j] > limit), None)
            if twin is not None:
                row |= {"kept": False, "reason": f"a copy of {some[twin]['id']}"}
                dropped += 1
    return dropped


def write_lists(rows: list[dict], out: Path) -> None:
    """report.json for the loader, and CREDITS.csv for the creators."""
    fields = ("id", "group", "license", "kept", "reason", "split")
    shapes = [{k: r[k] for k in fields} | {"repairs": ["made solid"]} for r in rows]
    report = {"grid": GRID, "packed": True, "shapes": shapes}
    text = json.dumps(report, indent=1, ensure_ascii=False)
    (out / "report.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    with open(out / "CREDITS.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, CREDIT_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        changes = "scaled to size 1, made solid, turned into distances, points and photos"
        for row in rows:
            if row["kept"]:
                writer.writerow(row | {"object_id": row["id"], "changes": changes})


def wanted(lists: Path, per_group: int | None) -> list[dict]:
    """The rows of both lists, maybe only the first of each group and source."""
    rows = furniture(lists / "abo")
    listed = lists / "objaverse" / "objects.csv"
    if listed.exists():
        with open(listed, newline="", encoding="utf-8") as f:
            rows += sorted(csv.DictReader(f), key=lambda r: lucky_number(r["id"]))
    if per_group is None:
        return rows
    seen, out = Counter(), []
    for row in rows:
        key = (row["creator"] == "Amazon.com", row["group"])
        seen[key] += 1
        if seen[key] <= per_group:
            out.append(row)
    return out


def main() -> int:
    """Prepare all objects in parallel, then write the lists and measure the size."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--lists", type=Path, default=ROOT / "downloads/packs")
    parser.add_argument("--out", type=Path, default=ROOT / "downloads/furniture-baseline")
    parser.add_argument("--per-group", type=int, help="objects per group and source (default: all)")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    shapes = args.out / "shapes"
    shapes.mkdir(parents=True, exist_ok=True)
    rows, start = wanted(args.lists, args.per_group), time.perf_counter()
    todo = [r for r in rows if not (shapes / f"{r['id']}.safetensors").exists()]
    failed, fresh = {}, multiprocessing.get_context("spawn")
    with futures.ProcessPoolExecutor(args.workers, mp_context=fresh) as pool:
        jobs = [pool.submit(job, r, shapes / f"{r['id']}.safetensors") for r in todo]
        for done in futures.as_completed(jobs):
            name, problem = done.result()
            if problem:
                failed[name] = problem
    minutes = (time.perf_counter() - start) / 60
    for row in rows:
        # Its own number: the order of the list also comes from the lucky number of the name.
        split = "test" if lucky_number("split " + row["id"]) < TEST_SHARE else "train"
        row |= {"kept": row["id"] not in failed, "reason": failed.get(row["id"], "")}
        row["split"] = split
    copies = drop_copies(rows, shapes)
    write_lists(rows, args.out)
    kept = [r for r in rows if r["kept"]]
    size = sum((shapes / f"{r['id']}.safetensors").stat().st_size for r in kept)
    every = len(wanted(args.lists, None))
    whole = size / max(1, len(kept)) * every * len(kept) / len(rows) / 1e9
    print(f"{len(rows)} objects: {len(kept)} kept, {len(failed)} failed, {copies} copies")
    print(f"{size / 1e6 / max(1, len(kept)):.2f} MB for each object, {minutes:.1f} minutes")
    print(f"all {every} listed objects would need about {whole:.1f} GB (goal: {LIMIT_GB:.0f} GB)")
    for name, problem in list(failed.items())[:5]:
        print(f"  {name}: {problem}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
