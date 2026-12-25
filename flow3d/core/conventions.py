"""One set of rules for axes, size, faces, grids and colors.

Everything inside the project follows these rules. Files are converted only when they are read
or written.

- Axes: right-handed, +Y is up, the front faces +Z (the same as glTF).
- Size: centered at the origin, longest side exactly 1, so shapes fit in [-0.5, 0.5].
- Faces: counter-clockwise when seen from outside.
- Distance: negative inside, zero on the surface, positive outside.
- Grids: indexed [x, y, z], with values at cell centers.
- Colors: linear inside the code, sRGB only in saved files.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

# Turns a z-up file (up +Z, front -Y) into our axes (up +Y, front +Z).
Z_UP_TO_OURS = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


@dataclass
class Mesh:
    """Triangles: `vertices` (N x 3), `faces` (M x 3 indices), optional `colors` (N x 3, linear)."""

    vertices: np.ndarray
    faces: np.ndarray
    colors: np.ndarray | None = None

    def triangle_centers(self) -> np.ndarray:
        """The middle point of every triangle (M x 3)."""
        return self.vertices[self.faces].mean(axis=1)

    def flipped(self) -> "Mesh":
        """The same mesh with every face turned the other way."""
        return Mesh(self.vertices, self.faces[:, ::-1].copy(), self.colors)


# ---------------------------------------------------------------------------------- grids


def cell_centers(n: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """Positions of the cell centers of an n x n x n grid, shape (n, n, n, 3)."""
    line = (torch.arange(n, device=device) + 0.5) / n - 0.5
    return torch.stack(torch.meshgrid(line, line, line, indexing="ij"), dim=-1)


def cell_to_world(index: torch.Tensor, n: int) -> torch.Tensor:
    """Center position of cells given by integer index (..., 3)."""
    return (index.float() + 0.5) / n - 0.5


def world_to_cell(points: torch.Tensor, n: int) -> torch.Tensor:
    """Index of the cell that holds each point (..., 3), clamped to the grid."""
    return ((points + 0.5) * n).floor().long().clamp(0, n - 1)


def with_border(values: torch.Tensor) -> torch.Tensor:
    """Add one layer of outside cells around distance grids (batch, n, n, n).

    Shapes touch the edge of the cube, and the outermost cell centers lie half a cell inside it.
    Without this layer, a surface at the edge would be left open.
    """
    n = values.shape[-1]
    out = torch.nn.functional.pad(values[:, None], (1,) * 6, mode="replicate")[:, 0]
    edge = torch.ones_like(out[0], dtype=torch.bool)
    edge[1:-1, 1:-1, 1:-1] = False
    return torch.where(edge, (out + 1 / n).clamp(min=0.5 / n), out)


# ---------------------------------------------------------------------------------- size and faces


def normalize(mesh: Mesh) -> tuple[Mesh, np.ndarray, float]:
    """Center a mesh and make its longest side 1. Also returns the old center and scale."""
    low, high = mesh.vertices.min(axis=0), mesh.vertices.max(axis=0)
    center, scale = (low + high) / 2, float((high - low).max())
    if not scale > 0:
        raise ValueError("the mesh has no size: all its points are in one place")
    return Mesh((mesh.vertices - center) / scale, mesh.faces, mesh.colors), center, scale


def signed_volume(mesh: Mesh) -> float:
    """Volume of a closed mesh. Positive when its faces point outward."""
    a, b, c = np.moveaxis(mesh.vertices[mesh.faces], 1, 0)
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


# ---------------------------------------------------------------------------------- files


def from_file_axes(vectors: np.ndarray, up: str) -> np.ndarray:
    """Turn vectors from a file with the given up axis ("y" or "z") into our axes."""
    if up not in ("y", "z"):
        raise ValueError(f"up must be 'y' or 'z', not {up!r}")
    return vectors if up == "y" else vectors @ Z_UP_TO_OURS.T


def to_file_axes(vectors: np.ndarray, up: str) -> np.ndarray:
    """The reverse of `from_file_axes`."""
    if up not in ("y", "z"):
        raise ValueError(f"up must be 'y' or 'z', not {up!r}")
    return vectors if up == "y" else vectors @ Z_UP_TO_OURS


def default_up(path: Path | str) -> str:
    """The usual up axis of a file type: STL and PLY tools use z, the others use y."""
    return "z" if Path(path).suffix.lower() in (".stl", ".ply") else "y"


def read_mesh(path: Path | str, up: str | None = None) -> Mesh:
    """Read a mesh file into our axes. Its size is kept; call `normalize` to change that."""
    import trimesh

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"no such mesh file: {path}")
    loaded = trimesh.load_scene(path).to_mesh()
    if len(loaded.faces) == 0:
        raise ValueError(f"{path.name} has no triangles")
    vertices = from_file_axes(np.asarray(loaded.vertices, dtype=np.float64), up or default_up(path))
    return Mesh(vertices, np.asarray(loaded.faces, dtype=np.int64))


def write_mesh(path: Path | str, mesh: Mesh, up: str | None = None) -> Path:
    """Write a mesh file in the usual axes of its type. Returns the path."""
    import trimesh

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = trimesh.Trimesh(
        to_file_axes(mesh.vertices, up or default_up(path)), mesh.faces, process=False
    )
    if mesh.colors is not None:
        colors = linear_to_srgb(torch.as_tensor(mesh.colors)).numpy()
        out.visual.vertex_colors = (colors * 255).round().astype(np.uint8)
    elif path.suffix.lower() == ".glb":  # a soft blue is easier to see than plain white
        paint = trimesh.visual.material.PBRMaterial(
            baseColorFactor=[86, 142, 214, 255], metallicFactor=0.0, roughnessFactor=0.8
        )
        out.visual = trimesh.visual.TextureVisuals(material=paint)
    out.export(path)
    return path


# ---------------------------------------------------------------------------------- colors


def linear_to_srgb(x: torch.Tensor) -> torch.Tensor:
    """Linear color to the values stored in picture files, both in [0, 1]."""
    x = x.clamp(0, 1)
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clamp(min=1e-8) ** (1 / 2.4) - 0.055)


def srgb_to_linear(x: torch.Tensor) -> torch.Tensor:
    """The reverse of `linear_to_srgb`."""
    x = x.clamp(0, 1)
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


# ---------------------------------------------------------------------------------- the "L" shape

# Three arms from one corner: tall along y, medium along x, short along z. Any turned, mirrored
# or stretched copy looks different, so mistakes show up at once. Each row: low corner, high corner.
L_BOXES = np.array(
    [
        [[-0.3, -0.5, -0.2], [-0.1, 0.5, 0.0]],  # tall arm, up
        [[-0.3, -0.5, -0.2], [0.3, -0.3, 0.0]],  # medium arm, to the right
        [[-0.3, -0.5, -0.2], [-0.1, -0.3, 0.2]],  # short arm, to the front
    ]
)


def box_distance(points: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
    """Exact signed distance from points (..., 3) to a box."""
    q = (points - (low + high) / 2).abs() - (high - low) / 2
    return q.clamp(min=0).norm(dim=-1) + q.amax(dim=-1).clamp(max=0)


def l_shape_distance(points: torch.Tensor) -> torch.Tensor:
    """Signed distance to the "L". Exact outside; inside, it can be too close to zero."""
    boxes = torch.as_tensor(L_BOXES, dtype=points.dtype, device=points.device)
    return torch.stack([box_distance(points, low, high) for low, high in boxes]).amin(dim=0)


def boxes_mesh(boxes: np.ndarray) -> Mesh:
    """Boxes (count, 2, 3) joined into one closed mesh without any walls inside."""
    # Rounding joins sides that differ only by a tiny calculation error.
    lines = [np.unique(boxes[:, :, axis].round(9).ravel()) for axis in range(3)]
    middle = np.stack(
        np.meshgrid(*[(line[1:] + line[:-1]) / 2 for line in lines], indexing="ij"), axis=-1
    )
    low, high = boxes[:, None, None, None, 0], boxes[:, None, None, None, 1]
    full = ((middle > low) & (middle < high)).all(axis=-1).any(axis=0)
    vertices: dict[tuple, int] = {}
    faces = []
    for cell in np.argwhere(full):
        for axis in range(3):
            for side in (0, 1):
                near = cell.copy()
                near[axis] += 1 if side else -1
                if (near >= 0).all() and (near < full.shape).all() and full[tuple(near)]:
                    continue  # a shared wall between two filled cells is not surface
                u, v = (axis + 1) % 3, (axis + 2) % 3
                ring = []
                for du, dv in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    corner = cell.copy()
                    corner[axis] += side
                    corner[u] += du
                    corner[v] += dv
                    ring.append(vertices.setdefault(tuple(corner), len(vertices)))
                ring = ring if side else ring[::-1]
                faces += [[ring[0], ring[1], ring[2]], [ring[0], ring[2], ring[3]]]
    points = np.array([[lines[a][key[a]] for a in range(3)] for key in vertices])
    return Mesh(points, np.array(faces))


def l_shape_mesh() -> Mesh:
    """The "L" as a closed mesh."""
    return boxes_mesh(L_BOXES)
