# GENERATED from chapters/ch03_training_data/main.py: edit the chapter, not this file.
"""Library code from chapters/ch03_training_data. Its page explains every line."""

import importlib.util
import tempfile
from pathlib import Path

import numpy as np
import torch

from flow3d.core.conventions import Mesh, linear_to_srgb, write_mesh
from flow3d.core.pictures import view_axes
from flow3d.geometry.render import render

DISTANCE, ANGLE = 2.0, 40.0  # camera distance, and how wide it sees in degrees


def camera_angles(count: int) -> list[tuple[float, float]]:
    """Cameras around the object, by turns looking a little and a lot from above."""
    return [(35.0 + 360 * i / count, 15.0 if i % 2 else 30.0) for i in range(count)]


def with_mitsuba(mesh: Mesh, size: int, turn: float, tilt: float, quality: int = 32) -> np.ndarray:
    """One picture with real light, (size, size, 4), linear colors and a mask."""
    import mitsuba as mi

    mi.set_variant("scalar_rgb")  # this variant needs no extra system packages
    mi.set_log_level(mi.LogLevel.Error)
    right, up, toward = view_axes(turn, tilt).tolist()
    camera = mi.ScalarTransform4f().look_at([DISTANCE * t for t in toward], [0, 0, 0], [0, 1, 0])
    film = {"type": "hdrfilm", "width": size, "height": size, "pixel_format": "rgba"}
    paint = {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.09, 0.27, 0.67]}}
    sun = [-toward[i] - 0.5 * right[i] - 1.2 * up[i] for i in range(3)]
    with tempfile.TemporaryDirectory() as folder:
        path = write_mesh(Path(folder) / "shape.ply", mesh, up="y")
        scene = mi.load_dict({
            "type": "scene",
            "integrator": {"type": "path", "max_depth": 4, "hide_emitters": True},
            "sensor": {"type": "perspective", "fov": ANGLE, "to_world": camera, "film": film,
                       "sampler": {"type": "independent", "sample_count": quality}},
            "sky": {"type": "constant", "radiance": 0.7},
            "sun": {"type": "directional", "direction": sun, "irradiance": 1.8},
            "shape": {"type": "ply", "filename": str(path), "face_normals": True,
                      "paint": {"type": "twosided", "inner": paint}},
        })
        return np.array(mi.render(scene))


def render_views(mesh: Mesh, count: int = 8, size: int = 128, tool: str = "auto") -> dict:
    """Pictures from all around: "views" (count, size, size, 4) and "cameras" (count, 4).

    Each camera is (turn, tilt, distance, angle of view). `tool` is "mitsuba", "own" or "auto".
    """
    if tool == "auto":
        tool = "mitsuba" if importlib.util.find_spec("mitsuba") else "own"
    views, cameras = [], []
    for turn, tilt in camera_angles(count):
        if tool == "mitsuba":
            picture = torch.from_numpy(with_mitsuba(mesh, size, turn, tilt)).float()
            color, mask = linear_to_srgb(picture[..., :3]), picture[..., 3:].clamp(0, 1)
        else:
            drawn = render(mesh, size, turn, tilt, DISTANCE, ANGLE)
            color, mask = drawn["color"], drawn["mask"][..., None].float()
        views.append((torch.cat([color * (mask > 0), mask], dim=-1) * 255).round().byte())
        cameras.append([turn, tilt, DISTANCE, ANGLE])
    return {"views": torch.stack(views), "cameras": torch.tensor(cameras)}
