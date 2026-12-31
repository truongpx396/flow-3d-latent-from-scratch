# GENERATED from chapters/ch03_training_data/main.py: edit the chapter, not this file.
"""Library code from chapters/ch03_training_data. Its page explains every line."""

import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file

from flow3d.core.conventions import read_mesh, write_mesh
from flow3d.core.metrics import overlap_matrix
from flow3d.core.settings import SettingsError
from flow3d.core.stages import GridField, ShapeSource, register
from flow3d.data.clean import clean, distance_grid
from flow3d.data.credits import license_problem, read_credits, read_opt_outs
from flow3d.data.render_views import render_views
from flow3d.data.sample import describe
from flow3d.data.split import groups, split

ENDINGS = (".glb", ".gltf", ".obj", ".ply", ".stl", ".off")


def clean_folder(source: Path, grid: int, need_license: bool = True) -> tuple:
    """Clean every mesh of a file or folder. Returns report rows, meshes and distance grids."""
    source = Path(source)
    folder = source if source.is_dir() else source.parent
    files = sorted(f for f in folder.iterdir() if f.suffix.lower() in ENDINGS)
    files = files if source.is_dir() else [source]
    credits, opted_out = read_credits(folder) or {}, read_opt_outs(folder)
    rows, meshes, grids = [], {}, {}
    for file in files:
        credit = credits.get(file.stem)
        row = {"id": file.stem, "license": credit["license"] if credit else "unknown"}
        reason, repairs = license_problem(credit, opted_out) if need_license else "", []
        if not reason:
            try:
                result = clean(read_mesh(file))
                reason, repairs, meshes[file.stem] = result.reason, result.repairs, result.mesh
            except Exception as problem:  # a file that cannot be read must not stop the others
                reason = f"it cannot be read: {problem}"
        if not reason:
            grids[file.stem] = distance_grid(meshes[file.stem], grid)
        rows.append(row | {"kept": not reason, "reason": reason, "repairs": repairs})
    return rows, meshes, grids


def drop_copies(rows: list[dict], grids: dict[str, torch.Tensor]) -> None:
    """Reject copies, and give the remaining rows a group and a split."""
    kept = sorted((r for r in rows if r["kept"]), key=lambda r: (len(r["repairs"]), r["id"]))
    if not kept:
        return
    every = torch.stack([grids[row["id"]] for row in kept])
    similar = overlap_matrix(every, every)
    for i, row in enumerate(kept):
        for j in range(i):
            if row["kept"] and kept[j]["kept"] and similar[i, j] > 0.9:
                row["kept"] = False
                row["reason"] = f"a copy of {kept[j]['id']} (overlap {similar[i, j]:.2f})"
    alive = [i for i, row in enumerate(kept) if row["kept"]]
    group = groups(similar[alive][:, alive], limit=0.7)
    parts = split([kept[i]["id"] for i in alive], group)
    for i, g, part in zip(alive, group, parts, strict=True):
        kept[i] |= {"group": g, "split": part}


def prepare(source: Path, out: Path, grid: int = 32, views: int = 0, pack: bool = False) -> list:
    """Clean a file or folder, and write clean meshes, a report and maybe a data pack."""
    out = Path(out)
    rows, meshes, grids = clean_folder(source, grid, need_license=pack)
    drop_copies(rows, grids)
    for i, row in enumerate(rows):
        if not row["kept"]:
            continue
        name, mesh = row["id"], meshes[row["id"]]
        write_mesh(out / "clean" / f"{name}.glb", mesh)
        if pack:
            tensors = describe(mesh, seed=i) | {"grid": grids[name]}
            tensors |= render_views(mesh, views) if views else {}
            (out / "shapes").mkdir(exist_ok=True)
            tensors = {k: v.contiguous() for k, v in tensors.items()}
            save_file(tensors, str(out / "shapes" / f"{name}.safetensors"))
    out.mkdir(parents=True, exist_ok=True)
    report = {"grid": grid, "packed": pack, "shapes": rows}
    text = json.dumps(report, indent=2, ensure_ascii=False)
    (out / "report.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    return rows


EXTRAS = ("surface_points", "surface_normals", "sharp_points", "query_points")
EXTRAS += ("query_distance", "views")


def complete(shape: dict) -> dict[str, torch.Tensor]:
    """The tensors of one stored object, in the form that training expects."""
    out = {n: v.float() if v.is_floating_point() else v for n, v in shape.items()}
    if "sharp_points" in out and len(out["sharp_points"]) == 0:  # round objects have no edges
        out["sharp_points"] = out["surface_points"][:1024]
    if "views_webp" in out:  # photos as compressed files, one after the other
        ends = out["views_ends"].tolist()
        files = [out["views_webp"][a:b].numpy() for a, b in zip([0, *ends], ends, strict=False)]
        photos = [np.array(Image.open(io.BytesIO(f.tobytes())).convert("RGBA")) for f in files]
        out["views"] = torch.from_numpy(np.stack(photos))
    return out


@register("shape_source", "pack")
class PackShapes(ShapeSource):
    """Shapes from a data pack made by `prepare`."""

    def __init__(self, settings):
        self.folder, self.grid = Path(settings.data.pack), settings.data.grid
        if not settings.data.pack or not (self.folder / "report.json").exists():
            raise SettingsError(
                f"data.pack={settings.data.pack!r} is not a data pack. "
                "Make one with: flow3d data FOLDER --pack"
            )
        self.report = json.loads((self.folder / "report.json").read_text(encoding="utf-8"))
        self.card, wanted = self.folder.name, set(settings.data.categories)
        rows = self.report["shapes"]
        if wanted - {r.get("group") for r in rows}:
            raise SettingsError(f"{self.folder} does not know all of data.categories: {wanted}")
        self.report["shapes"] = [r for r in rows if not wanted or r.get("group") in wanted]

    def items(self, split: str) -> GridField:
        """The distance grids of one split, with points and photos if the pack has them."""
        if self.report["grid"] != self.grid:
            raise SettingsError(f"this pack has data.grid={self.report['grid']}, not {self.grid}")
        names = [r["id"] for r in self.report["shapes"] if r["kept"] and r["split"] == split]
        if not names:
            raise SettingsError(f"the pack {self.folder} has no shapes in the {split} split")
        files = [str(self.folder / "shapes" / f"{name}.safetensors") for name in names]
        shapes = [complete(load_file(file)) for file in files]
        shared = [n for n in EXTRAS if all(n in s for s in shapes)]
        extra = {n: torch.stack([s[n] for s in shapes]) for n in shared}
        return GridField(torch.stack([s["grid"].float() for s in shapes]), extra)
