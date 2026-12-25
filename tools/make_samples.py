"""Make the small 3D files in data/samples/. All of them come from formulas in this file.

    python tools/make_samples.py

Some files are damaged on purpose, so that chapter 03 has something to repair and to reject.
"""

import csv
import math
from pathlib import Path

import numpy as np

from flow3d.core.conventions import Mesh, boxes_mesh, write_mesh

FOLDER = Path(__file__).resolve().parents[1] / "data" / "samples"
COLUMNS = ("object_id", "title", "creator", "license", "link", "changes")
REPOSITORY = "https://github.com/truongpx396/flow-3d-latent-from-scratch"


def legs(half: float, thick: float, low: float, high: float) -> list:
    """Four legs at the corners of a square."""
    out = []
    for x in (-half, half - thick):
        for z in (-half, half - thick):
            out.append([[x, low, z], [x + thick, high, z + thick]])
    return out


def chair(back: float = 0.5) -> Mesh:
    """A seat, a back and four legs."""
    seat = [[-0.25, -0.05, -0.25], [0.25, 0.03, 0.25]]
    rest = [[-0.25, 0.03, -0.25], [0.25, back, -0.17]]
    return boxes_mesh(np.array([seat, rest, *legs(0.25, 0.08, -0.5, -0.05)]))


def table() -> Mesh:
    """A flat top and four legs."""
    top = [[-0.5, 0.2, -0.5], [0.5, 0.28, 0.5]]
    return boxes_mesh(np.array([top, *legs(0.45, 0.09, -0.35, 0.2)]))


def shelf() -> Mesh:
    """Two sides and four boards."""
    sides = [[[x, -0.5, -0.15], [x + 0.06, 0.5, 0.15]] for x in (-0.35, 0.29)]
    boards = [[[-0.29, y, -0.15], [0.29, y + 0.06, 0.15]] for y in (-0.5, -0.18, 0.13, 0.44)]
    return boxes_mesh(np.array(sides + boards))


def turned(profile: list, around: int = 24) -> Mesh:
    """Turn an outline around the y axis. The outline holds (radius, height), bottom to top."""
    outline = np.array(profile)
    points = [[0, outline[0, 1], 0], [0, outline[-1, 1], 0]]
    angles = 2 * math.pi * np.arange(around) / around
    for radius, height in outline:
        points += [[radius * math.sin(a), height, radius * math.cos(a)] for a in angles]
    faces = []
    last = 2 + (len(outline) - 1) * around
    for i in range(around):
        j = (i + 1) % around
        faces += [[0, 2 + j, 2 + i], [1, last + i, last + j]]  # bottom and top
        for ring in range(len(outline) - 1):
            a, b = 2 + ring * around, 2 + (ring + 1) * around
            faces += [[a + i, a + j, b + j], [a + i, b + j, b + i]]
    return Mesh(np.array(points, dtype=float), np.array(faces))


def lamp() -> Mesh:
    """A foot, a thin pole and a wide shade."""
    outline = [(0.2, -0.5), (0.2, -0.45), (0.04, -0.42), (0.04, 0.1), (0.3, 0.1), (0.18, 0.5)]
    return turned(outline)


def vase() -> Mesh:
    """A round belly with a narrow neck."""
    heights = np.linspace(-0.5, 0.5, 12)
    return turned([(0.2 + 0.12 * math.cos(4.5 * (h + 0.15)), h) for h in heights])


def bowling_pin() -> Mesh:
    """Wide below, narrow above, with a round head."""
    heights = np.linspace(-0.5, 0.47, 14)
    return turned([(0.11 + 0.07 * math.cos(6 * (h + 0.22)), h) for h in heights])


def moved(mesh: Mesh, scale: float, shift: tuple) -> Mesh:
    """The same shape with another size, in another place."""
    return Mesh(mesh.vertices * scale + np.array(shift), mesh.faces)


def joined(a: Mesh, b: Mesh) -> Mesh:
    """Two meshes in one file."""
    faces = np.concatenate([a.faces, b.faces + len(a.vertices)])
    return Mesh(np.concatenate([a.vertices, b.vertices]), faces)


def broken_chair() -> Mesh:
    """The chair with holes, turned faces, repeated faces, loose corners and an odd size."""
    whole, random = moved(chair(), 47.0, (130, 20, -60)), np.random.default_rng(0)
    faces = whole.faces[random.permutation(len(whole.faces))]
    faces = faces[2:]  # two faces are missing
    turn = random.random(len(faces)) < 0.25  # a quarter looks the wrong way
    faces[turn] = faces[turn][:, ::-1]
    faces = np.concatenate([faces, faces[:6]])  # six faces come twice
    loose = whole.vertices[faces].reshape(-1, 3)  # no two faces share a corner
    return Mesh(loose, np.arange(len(loose)).reshape(-1, 3))


def loose_triangles() -> Mesh:
    """Triangles in random places. Nothing here has an inside."""
    random = np.random.default_rng(1)
    centers = random.uniform(-1, 1, (60, 1, 3))
    return Mesh(
        (centers + random.normal(0, 0.12, (60, 3, 3))).reshape(-1, 3),
        np.arange(180).reshape(-1, 3),
    )


SAMPLES = {
    "chair": (chair(), "Chair"),
    "low_chair": (chair(0.25), "Chair with a low back"),
    "chair_again": (moved(chair(0.51), 3.0, (5, 0, 1)), "The first chair, three times as large"),
    "table": (table(), "Table"),
    "shelf": (shelf(), "Shelf"),
    "lamp": (lamp(), "Lamp"),
    "vase": (vase(), "Vase"),
    "bowling_pin": (bowling_pin(), "Bowling pin"),
    "broken_chair": (broken_chair(), "Damaged chair, for repair practice"),
    "loose_triangles": (loose_triangles(), "Loose triangles that nobody can repair"),
    "chair_and_lamp": (
        joined(moved(chair(), 1, (-0.6, 0, 0)), moved(lamp(), 1, (0.6, 0, 0))),
        "Two objects in one file",
    ),
}


def main() -> int:
    """Write every sample and the credit list."""
    for name, (mesh, _) in SAMPLES.items():
        write_mesh(FOLDER / f"{name}.glb", mesh)
    with open(FOLDER / "CREDITS.csv", "w", encoding="utf-8", newline="") as file:
        table = csv.writer(file, lineterminator="\n")
        table.writerow(COLUMNS)
        for name, (_, title) in SAMPLES.items():
            creator = "Flow-3D-Latent-from-Scratch"
            table.writerow([name, title, creator, "CC0-1.0", REPOSITORY, "none"])
    size = sum(f.stat().st_size for f in FOLDER.glob("*.glb"))
    print(f"wrote {len(SAMPLES)} files, {size / 1e6:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
