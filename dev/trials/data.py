"""Trial data (T101): real furniture from ABO as distance bands, photos and masks.

    uv run --group geometry python dev/trials/data.py --per-group 20 --workers 6
    uv run --group geometry python dev/trials/data.py --workers 32      # every object
    ... --views 0 --out downloads/tokens   # only the shapes, which is a much smaller download

Source: Amazon Berkeley Objects, CC BY 4.0, https://amazon-berkeley-objects.s3.amazonaws.com
Only the triangles and the color picture of each file are fetched, which is about half of it.
A stopped run continues where it was. Objects that fail are listed in failed.json.

One object becomes one file with these tensors, once for 256 cells per side and once for 128:

- cells_N (K, 3): which of the coarse cells hold surface. One coarse cell is 8 x 8 x 8 fine cells.
- band_N (K, 512): distances at the fine cell centers, -127..127 for -4..4 fine cells.
- views (V, 224, 224, 4): pictures with a mask. cameras (V, 4): turn, tilt, distance, angle of view.
"""

import argparse
import concurrent.futures as futures
import csv
import gzip
import io
import json
import multiprocessing
import os
import struct
import sys
import tempfile
import time
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file

from flow3d.core.conventions import cell_centers, linear_to_srgb
from flow3d.core.device import seeded
from flow3d.core.pictures import view_axes
from flow3d.data.split import lucky_number

ABO = "https://amazon-berkeley-objects.s3.amazonaws.com/"
FOLDER = Path("downloads/trial")  # ignored by git
GROUPS = {  # research R6
    "chair": ("CHAIR",),
    "sofa": ("SOFA", "BENCH"),
    "table": ("TABLE", "DESK"),
    "stool": ("STOOL_SEATING", "OTTOMAN"),
    "lamp": ("LAMP",),
    "cabinet": ("CABINET", "SHELF", "DRESSER"),
    "bed": ("BED", "BED_FRAME"),
}
TEST_SHARE = 0.1
SIDE = 8  # fine cells along one side of a coarse cell
BAND = 4  # distances are kept up to this many fine cells
SKIN = 0.75  # the solid starts this many fine cells away from the triangles
VIEWS, PIXELS = 8, 224
FIRST_CAMERA = (35.0, 20.0)  # turn and tilt of the first photo of every object
DISTANCE, ANGLE = 2.6, 40.0  # far enough that no part of any object is cut off


# ---------------------------------------------------------------------------------- the list


@dataclass
class Row:
    """One object of the list. Objects with the same `twin` have the same size and group."""

    id: str
    path: str
    group: str
    twin: str
    split: str


def fetch(address: str, first: int | None = None, last: int | None = None) -> bytes:
    """Bytes of a web address or a file, or only the bytes first..last."""
    if not address.startswith("https://"):
        data = Path(address).read_bytes()
        return data if first is None else data[first : last + 1]
    ask = urllib.request.Request(address)
    if first is not None:
        ask.add_header("Range", f"bytes={first}-{last}")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(ask, timeout=120) as answer:
                return answer.read()
        except OSError:  # also covers timeouts and HTTP errors
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def object_list(folder: Path) -> list[Row]:
    """All furniture objects, with their group and split. Different shapes come first."""
    path = folder / "objects.csv"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        table = gzip.decompress(fetch(ABO + "3dmodels/metadata/3dmodels.csv.gz")).decode()
        models = {row["3dmodel_id"]: row for row in csv.DictReader(io.StringIO(table))}
        parts = [f"{ABO}listings/metadata/listings_{x}.json.gz" for x in "0123456789abcdef"]
        with futures.ThreadPoolExecutor(8) as pool:
            listings = [gzip.decompress(data).splitlines() for data in pool.map(fetch, parts)]
        rows = arrange(models, (json.loads(line) for lines in listings for line in lines))
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(Row.__annotations__)
            writer.writerows([[r.id, r.path, r.group, r.twin, r.split] for r in rows])
    with open(path, newline="", encoding="utf-8") as f:
        return [Row(**row) for row in csv.DictReader(f)]


def arrange(models: dict[str, dict], listings) -> list[Row]:
    """Choose furniture, and give each object a group, a twin name and a split.

    Many objects are one shape in several colors. They have the same size to the millimeter, so
    they get one twin name and always land in the same split.
    """
    group_of = {kind: group for group, kinds in GROUPS.items() for kind in kinds}
    chosen = {}
    for item in listings:
        kind = (item.get("product_type") or [{}])[0].get("value")
        if item.get("3dmodel_id") in models and kind in group_of:
            chosen[item["3dmodel_id"]] = group_of[kind]
    twins = defaultdict(list)
    for name in sorted(chosen, key=lucky_number):
        size = [round(float(models[name][f"extent_{axis}"]), 3) for axis in "xyz"]
        twins[f"{chosen[name]}-{'-'.join(f'{s:.3f}' for s in size)}"].append(name)
    rows = []
    for twin, names in twins.items():
        split = "test" if lucky_number(twin) < TEST_SHARE else "train"
        for copy, name in enumerate(names):
            place = "3dmodels/original/" + models[name]["path"]
            rows.append((copy, Row(name, place, chosen[name], twin, split)))
    return [row for _, row in sorted(rows, key=lambda pair: pair[0])]


# ---------------------------------------------------------------------------------- one file


@dataclass
class Part:
    """Some triangles with one paint."""

    vertices: np.ndarray  # (N, 3)
    faces: np.ndarray  # (M, 3)
    places: np.ndarray | None  # where each vertex lies in the picture (N, 2), from the top left
    paint: np.ndarray | tuple  # a picture (h, w, 3) of bytes, or one linear color
    surface: np.ndarray | tuple = (1.0, 0.0)  # the same for roughness and metalness (h, w, 2)


def read_parts(address: str, painted: bool = True, surfaces: bool = False) -> list[Part]:
    """Triangles and colors of a GLB file, in our axes (glTF already uses them) and our size.

    Without `painted`, the pictures are not fetched. They are most of the download. The pictures
    of roughness and metalness come only with `surfaces`.
    """
    start = fetch(address, 0, 65535)
    length = struct.unpack("<I", start[12:16])[0]
    if length + 20 > len(start):
        start = fetch(address, 0, length + 19)
    facts, base = json.loads(start[20 : 20 + length]), length + 28

    def view(number: int, skip: int = 0, count: int | None = None) -> bytes:
        v = facts["bufferViews"][number]
        first = base + v.get("byteOffset", 0) + skip
        return fetch(address, first, first + (count or v["byteLength"]) - 1)

    def numbers(index: int) -> np.ndarray:
        a = facts["accessors"][index]
        kind = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]]
        wide = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]
        size = wide * np.dtype(kind).itemsize
        if facts["bufferViews"][a["bufferView"]].get("byteStride", size) != size:
            raise ValueError("mixed vertex data is not supported")
        data = view(a["bufferView"], a.get("byteOffset", 0), a["count"] * size)
        return np.frombuffer(data, kind).reshape(-1, wide)

    def paint(number: int | None) -> np.ndarray | tuple:
        material = facts["materials"][number] if number is not None else {}
        look = material.get("pbrMetallicRoughness", {})
        if "baseColorTexture" not in look or not painted:
            return tuple(look.get("baseColorFactor", [0.6, 0.6, 0.6])[:3])
        return picture(look["baseColorTexture"]["index"])

    def picture(texture: int) -> np.ndarray:
        source = facts["textures"][texture]["source"]
        image = Image.open(io.BytesIO(view(facts["images"][source]["bufferView"])))
        image = image.convert("RGB")
        image.thumbnail((1024, 1024))
        return np.asarray(image)

    def surface(number: int | None) -> np.ndarray | tuple:
        material = facts["materials"][number] if number is not None else {}
        look = material.get("pbrMetallicRoughness", {})
        if "metallicRoughnessTexture" in look and surfaces:  # green and blue, says the standard
            return picture(look["metallicRoughnessTexture"]["index"])[..., 1:]
        if not look:
            return 1.0, 0.0
        return look.get("roughnessFactor", 1.0), look.get("metallicFactor", 1.0)

    parts = []

    def walk(number: int, above: np.ndarray) -> None:
        node = facts["nodes"][number]
        here = above @ node_matrix(node)
        shape = facts["meshes"][node["mesh"]] if "mesh" in node else {"primitives": []}
        for p in shape["primitives"]:
            if p.get("mode", 4) != 4:  # points and lines have no surface
                continue
            v = numbers(p["attributes"]["POSITION"]).astype(np.float64)
            v = v @ here[:3, :3].T + here[:3, 3]
            f = numbers(p["indices"]) if "indices" in p else np.arange(len(v))
            uv = p["attributes"].get("TEXCOORD_0")
            places = None if uv is None else numbers(uv).astype(np.float32)
            faces = f.reshape(-1, 3).astype(np.int64)
            number = p.get("material")
            parts.append(Part(v, faces, places, paint(number), surface(number)))
        for child in node.get("children", []):
            walk(child, here)

    for root in facts["scenes"][facts.get("scene", 0)]["nodes"]:
        walk(root, np.eye(4))
    used = [part.vertices[np.unique(part.faces)] for part in parts if len(part.faces)]
    if not used:
        raise ValueError("the file has no triangles")
    low = np.min([v.min(0) for v in used], axis=0)
    high = np.max([v.max(0) for v in used], axis=0)
    for part in parts:
        part.vertices = (part.vertices - (low + high) / 2) / (high - low).max()
    return parts


def node_matrix(node: dict) -> np.ndarray:
    """The 4 x 4 matrix of a glTF node."""
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    x, y, z, w = node.get("rotation", [0, 0, 0, 1])
    turn = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    out = np.eye(4)
    out[:3, :3] = turn * np.array(node.get("scale", [1, 1, 1]))
    out[:3, 3] = node.get("translation", [0, 0, 0])
    return out


# ---------------------------------------------------------------------------------- distances


def to_blocks(grid: np.ndarray) -> np.ndarray:
    """(n, n, n) to (m, m, m, 512), where m = n / 8."""
    m = grid.shape[0] // SIDE
    cut = grid.reshape(m, SIDE, m, SIDE, m, SIDE).transpose(0, 2, 4, 1, 3, 5)
    return cut.reshape(m, m, m, SIDE**3)


def from_blocks(blocks: np.ndarray) -> np.ndarray:
    """The reverse of `to_blocks`."""
    m = blocks.shape[0]
    cut = blocks.reshape(m, m, m, SIDE, SIDE, SIDE).transpose(0, 3, 1, 4, 2, 5)
    return cut.reshape(m * SIDE, m * SIDE, m * SIDE)


def distance_band(vertices: np.ndarray, faces: np.ndarray, n: int) -> tuple:
    """Coarse cells with surface (K, 3), and the distances inside them (K, 512) as small numbers.

    Shop models are often open sheets, so "inside" is not defined by their triangles. We ask
    instead which places can be reached from far away without touching the object. Everything else
    is solid. The solid is therefore thicker than the triangles, by SKIN fine cells on each side.
    """
    import point_cloud_utils as pcu
    from scipy import ndimage

    m = n // SIDE
    v, f = np.ascontiguousarray(vertices, np.float64), np.ascontiguousarray(faces, np.int64)
    centers = cell_centers(m).reshape(-1, 3).double().numpy()
    coarse = pcu.closest_points_on_mesh(centers, v, f)[0]
    near = coarse <= 0.8661 / m + 2 / n  # half of the diagonal, plus a margin
    inner = cell_centers(SIDE).reshape(-1, 3).double().numpy() / m
    points = (centers[near][:, None] + inner).reshape(-1, 3)
    blocks = np.full((m**3, SIDE**3), 2.0 * BAND, dtype=np.float32)  # in fine cells
    blocks[near] = pcu.closest_points_on_mesh(points, v, f)[0].reshape(-1, SIDE**3) * n
    free = from_blocks(blocks.reshape(m, m, m, -1))
    # One free layer around the grid joins everything that can be reached from outside.
    number, _ = ndimage.label(np.pad(free > SKIN, 1, constant_values=True))
    outside = (number == number[0, 0, 0])[1:-1, 1:-1, 1:-1]
    # Triangles hidden deep inside must not pull the distance toward zero.
    depth = ndimage.distance_transform_edt(np.pad(~outside, 1))[1:-1, 1:-1, 1:-1] - 1
    signed = np.where(outside, free - SKIN, -np.maximum(free + SKIN, depth))
    skin = ~outside & (free <= SKIN) & (depth <= 1)
    signed[skin] = (free - SKIN)[skin]  # between the triangles and the start of the solid
    touched = np.zeros((n, n, n), dtype=bool)
    solid = np.pad(~outside, 1)  # a solid at the edge of the cube also has a surface there
    for axis in range(3):
        a = np.moveaxis(solid, axis, 0)
        change = np.moveaxis(a[1:] != a[:-1], 0, axis)
        middle = tuple(slice(None) if i == axis else slice(1, -1) for i in range(3))
        change = np.moveaxis(change[middle], axis, 0)
        spot = np.moveaxis(touched, axis, 0)
        spot |= change[1:] | change[:-1]
    active = to_blocks(touched).any(-1)
    values = to_blocks(signed)[active] / BAND * 127
    cells = np.argwhere(active).astype(np.uint8)
    return torch.from_numpy(cells), torch.from_numpy(values.clip(-127, 127).round().astype(np.int8))


def band_to_grid(cells: torch.Tensor, values: torch.Tensor, m: int) -> torch.Tensor:
    """A complete distance grid (8m, 8m, 8m) from a band. `values` (K, 512) are in -1..1.

    Cells without surface are completely outside or completely inside. Their neighbors decide.
    """
    from scipy import ndimage

    n = m * SIDE
    where = tuple(cells.long().numpy().T)
    values = values.detach().float().cpu().numpy()
    active = np.zeros((m, m, m), dtype=bool)
    active[where] = True
    vote = np.zeros((m + 2,) * 3)
    cube = values.reshape(-1, SIDE, SIDE, SIDE)
    for axis in range(3):
        for end in (0, -1):
            wall = np.sign(np.take(cube, end, axis=axis + 1)).sum((1, 2))
            place = [w + 1 for w in where]
            place[axis] = place[axis] + (1 if end else -1)
            np.add.at(vote, tuple(place), wall)
    vote = vote[1:-1, 1:-1, 1:-1]
    piece, count = ndimage.label(np.pad(~active, 1, constant_values=True))
    outer = piece[0, 0, 0]
    piece = piece[1:-1, 1:-1, 1:-1]
    total = np.bincount(piece.ravel(), weights=np.where(active, 0, vote).ravel())
    sign = np.where(total < 0, -1.0, 1.0)
    sign[outer] = 1.0
    blocks = np.repeat(sign[piece][..., None], SIDE**3, axis=-1).astype(np.float32)
    blocks[where] = values
    return torch.from_numpy(from_blocks(blocks)) * BAND / n


# ---------------------------------------------------------------------------------- pictures


def cameras(name: str, count: int) -> list[tuple[float, float]]:
    """Turn and tilt of each picture. The first is always the same: from the front right.

    The others are random, but mostly from the front, like shop photos.
    """
    spread = torch.rand(count, 2, generator=seeded(int(lucky_number(name) * 2**40)))
    angles = [(150 * a - 75, 5 + 35 * b) for a, b in spread.tolist()]
    return [FIRST_CAMERA, *angles[1:]]


def write_ply(path: Path, part: Part) -> None:
    """A binary PLY file with picture places, which Mitsuba can read."""
    uv = part.places if part.places is not None else np.zeros((len(part.vertices), 2))
    table = np.column_stack([part.vertices, uv[:, 0], uv[:, 1]]).astype("<f4")
    faces = np.empty(len(part.faces), dtype=[("n", "u1"), ("v", "<i4", 3)])
    faces["n"], faces["v"] = 3, part.faces
    lines = ["ply", "format binary_little_endian 1.0", f"element vertex {len(table)}"]
    lines += [f"property float {name}" for name in ("x", "y", "z", "u", "v")]
    lines += [f"element face {len(faces)}", "property list uchar int vertex_indices", "end_header"]
    path.write_bytes("\n".join(lines).encode() + b"\n" + table.tobytes() + faces.tobytes())


def photograph(parts: list[Part], angles: list[tuple], size: int = PIXELS) -> dict:
    """Pictures with the real colors of the object: "views" and "cameras"."""
    import mitsuba as mi

    mi.set_variant("scalar_rgb")
    mi.set_log_level(mi.LogLevel.Error)
    views = []
    with tempfile.TemporaryDirectory() as folder:
        scene = {
            "type": "scene",
            "integrator": {"type": "path", "max_depth": 4, "hide_emitters": True},
            "sky": {"type": "constant", "radiance": 0.7},
        }
        for i, part in enumerate(parts):
            if not len(part.faces):
                continue
            path = Path(folder) / f"{i}.ply"
            write_ply(path, part)
            if isinstance(part.paint, tuple):
                color = {"type": "rgb", "value": list(part.paint)}
            else:
                color = {"type": "bitmap", "bitmap": mi.Bitmap(part.paint)}
            matte = {"type": "twosided", "inner": {"type": "diffuse", "reflectance": color}}
            shape = {"type": "ply", "filename": str(path), "face_normals": True}
            scene[f"shape{i}"] = shape | {"paint": matte}
        for turn, tilt in angles:
            right, up, toward = view_axes(turn, tilt).tolist()
            place = mi.ScalarTransform4f().look_at(
                [DISTANCE * t for t in toward], [0, 0, 0], [0, 1, 0]
            )
            film = {"type": "hdrfilm", "width": size, "height": size, "pixel_format": "rgba"}
            sampler = {"type": "independent", "sample_count": 16}
            sun = [-toward[i] - 0.5 * right[i] - 1.2 * up[i] for i in range(3)]
            scene["sensor"] = {
                "type": "perspective",
                "fov": ANGLE,
                "to_world": place,
                "film": film,
                "sampler": sampler,
            }
            scene["sun"] = {"type": "directional", "direction": sun, "irradiance": 1.8}
            picture = torch.from_numpy(np.array(mi.render(mi.load_dict(scene)))).float()
            mask = picture[..., 3:].clamp(0, 1)
            color = linear_to_srgb(picture[..., :3] / mask.clamp(min=1e-3)) * (mask > 0)
            views.append((torch.cat([color, mask], -1) * 255).round().byte())
    facts = [[turn, tilt, DISTANCE, ANGLE] for turn, tilt in angles]
    return {"views": torch.stack(views), "cameras": torch.tensor(facts)}


# ---------------------------------------------------------------------------------- all objects


def prepare(address: str, name: str, out: Path, views: int = VIEWS) -> None:
    """Turn one file into one file of tensors."""
    parts = read_parts(address, painted=views > 0)
    shift = np.cumsum([0] + [len(p.vertices) for p in parts])
    vertices = np.concatenate([p.vertices for p in parts])
    faces = np.concatenate([p.faces + s for p, s in zip(parts, shift, strict=False)])
    tensors = {}
    for n in (256, 128):
        tensors[f"cells_{n}"], tensors[f"band_{n}"] = distance_band(vertices, faces, n)
    if views:
        tensors |= photograph(parts, cameras(name, views))
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix(".partial")
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(partial))
    os.replace(partial, out)


def _job(job: tuple) -> tuple[str, str]:
    """One object in its own process. Returns its name, and what went wrong."""
    address, name, out, views = job
    try:
        prepare(address, name, out, views)
    except Exception as problem:  # one bad file must not stop the others
        return name, f"{type(problem).__name__}: {problem}"
    return name, ""


def shape_file(folder: Path, name: str) -> Path:
    """Where the tensors of one object are."""
    return folder / "shapes" / f"{name}.safetensors"


def ready(folder: Path, split: str | None = None, groups: list[str] | None = None) -> list[Row]:
    """The objects that are prepared, maybe only those of one split and some groups."""
    return [
        row
        for row in object_list(folder)
        if split in (None, row.split)
        and (not groups or row.group in groups)
        and shape_file(folder, row.id).exists()
    ]


def load_object(folder: Path, name: str) -> dict[str, torch.Tensor]:
    """The tensors of one object."""
    return load_file(str(shape_file(folder, name)))


def choose(rows: list[Row], per_group: int | None) -> list[Row]:
    """The first objects of each group. The list starts with different shapes, not with colors."""
    seen, out = Counter(), []
    for row in rows:
        seen[row.group] += 1
        if per_group is None or seen[row.group] <= per_group:
            out.append(row)
    return out


def main() -> int:
    """Prepare objects in parallel."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--per-group", type=int, help="objects per group (default: all)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--views", type=int, default=VIEWS)
    parser.add_argument("--out", type=Path, default=FOLDER)
    args = parser.parse_args()
    rows = choose(object_list(args.out), args.per_group)
    todo = [r for r in rows if not shape_file(args.out, r.id).exists()]
    print(f"{len(rows)} objects, {len(todo)} still to prepare")
    jobs = [(ABO + r.path, r.id, shape_file(args.out, r.id), args.views) for r in todo]
    start, failed = time.perf_counter(), {}
    # Fresh processes: Mitsuba must not be copied from a running one.
    fresh = multiprocessing.get_context("spawn")
    with futures.ProcessPoolExecutor(args.workers, mp_context=fresh) as pool:
        done = futures.as_completed([pool.submit(_job, job) for job in jobs])
        for i, (name, problem) in enumerate((one.result() for one in done), start=1):
            if problem:
                failed[name] = problem
            if i % max(1, len(jobs) // 20) == 0 or i == len(jobs):
                minutes = (time.perf_counter() - start) / 60
                print(f"  {i}/{len(jobs)} in {minutes:.1f} min, {len(failed)} failed", flush=True)
    (args.out / "failed.json").write_text(json.dumps(failed, indent=2) + "\n", encoding="utf-8")
    counts = Counter((r.split, r.group) for r in ready(args.out))
    for split in ("train", "test"):
        print(split, {g: counts[split, g] for g in GROUPS})
    return 1 if len(failed) > 0.05 * max(1, len(jobs)) else 0


if __name__ == "__main__":
    sys.exit(main())
