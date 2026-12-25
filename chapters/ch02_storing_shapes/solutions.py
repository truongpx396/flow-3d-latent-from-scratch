# %% [markdown]
# # Worked solutions: ways to store a shape
#
# Try each task yourself first. Your answer may look different and still be right.

# %%
import torch

from flow3d.core.conventions import Mesh, l_shape_distance
from flow3d.core.exercises import check_all

from exercises import check_e1, check_e2, check_e3, check_e4, check_e5

# %% [markdown]
# ## ch02.e1: where does the surface cross?
#
# This is step 2 of marching cubes. The signs of da and db differ, so we never divide by zero.


# %%
def e1(a: float, b: float, da: float, db: float) -> float:
    """Position of the surface between a and b."""
    return a + da / (da - db) * (b - a)


# %% [markdown]
# ## ch02.e2: memory of a grid
#
# 512 cells per side need 537 megabytes, and 1024 need 4,295. A training batch holds many shapes, so real limits are much lower.


# %%
def e2_megabytes(n: int) -> float:
    """Megabytes of a grid with n cells per side."""
    return n**3 * 4 / 1_000_000


def e2_largest() -> int:
    """The largest size that fits into 1,000 megabytes."""
    return max(n for n in (64, 128, 256, 512, 1024) if e2_megabytes(n) <= 1000)


# %% [markdown]
# ## ch02.e3: spot the mirrored shape
#
# A flipped "L" has at least one arm in a place where the right one has air. So some points are far from the right surface.


# %%
def e3(points: torch.Tensor) -> bool:
    """True when the points lie on the right "L"."""
    return l_shape_distance(points).abs().max().item() < 1e-3


# %% [markdown]
# ## ch02.e4: join and cut with distances
#
# The signs are always right. The size of the distance can be a little too small after such a step. The surface stays in the right place.


# %%
def e4(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Joined, shared, and a without b."""
    return torch.minimum(a, b), torch.maximum(a, b), torch.maximum(a, -b)


# %% [markdown]
# ## ch02.e5: inside or outside with a ray
#
# This works for closed meshes only. One missing triangle gives wrong answers for every point whose ray flies through the hole. The winding number is only off by a little there.


# %%
def e5(points: torch.Tensor, mesh: Mesh) -> torch.Tensor:
    """True for points inside the mesh."""
    corners = torch.as_tensor(mesh.vertices[mesh.faces], dtype=torch.float64)
    a, b, c = corners.unbind(dim=1)
    direction = torch.tensor([0.123, 0.456, 0.789], dtype=torch.float64)
    matrix = torch.stack([-direction.expand_as(a), b - a, c - a], dim=-1)
    right_side = points.double()[:, None] - a
    t, u, v = torch.linalg.solve(matrix[None], right_side[..., None])[..., 0].unbind(dim=-1)
    hits = (t > 0) & (u >= 0) & (v >= 0) & (u + v <= 1)
    return hits.sum(dim=1) % 2 == 1


# %% [markdown]
# ## The same checks as in the exercises
#
# All of them should say "correct".

# %%
if __name__ == "__main__":
    check_all(
        {
            "ch02.e1": lambda: check_e1(e1),
            "ch02.e2": lambda: check_e2(e2_megabytes, e2_largest),
            "ch02.e3": lambda: check_e3(e3),
            "ch02.e4": lambda: check_e4(e4),
            "ch02.e5": lambda: check_e5(e5),
        }
    )
