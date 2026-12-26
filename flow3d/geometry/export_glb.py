# GENERATED from chapters/ch16_clean_mesh/main.py: edit the chapter, not this file.
"""Library code from chapters/ch16_clean_mesh. Its page explains every line."""

import io
import json
import struct
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from flow3d.core.conventions import Mesh, linear_to_srgb
from flow3d.core.stages import Decoder, Field, register
from flow3d.core.surface import grid_to_mesh
from flow3d.geometry.bake import bake
from flow3d.geometry.cleanup import cleanup
from flow3d.geometry.simplify import simplify, surface_gap
from flow3d.geometry.unwrap import unwrap, unwrap_with_xatlas


def corner_normals(mesh: Mesh, sharp: float = 40.0) -> np.ndarray:
    """A direction for each corner of each triangle, (triangles, 3, 3). Sharp edges stay sharp."""
    a, b, c = np.moveaxis(mesh.vertices[mesh.faces], 1, 0)
    large = np.cross(b - a, c - a)  # longer for larger triangles, so they count more
    unit = large / np.maximum(np.linalg.norm(large, axis=1, keepdims=True), 1e-20)
    point = mesh.faces.ravel()
    order, count = np.argsort(point, kind="stable"), np.bincount(point)
    start, many = np.cumsum(count) - count, count[point]
    mine = np.repeat(np.arange(len(point)), many)  # all pairs of corners in the same place
    step = np.arange(len(mine)) - np.repeat(np.cumsum(many) - many, many)
    other = order[start[point[mine]] + step]
    close = (unit[mine // 3] * unit[other // 3]).sum(1) > np.cos(np.radians(sharp))
    total = np.zeros((len(point), 3))
    np.add.at(total, mine[close], large[other[close] // 3])
    total /= np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-20)
    return np.where((total == 0).all(1, keepdims=True), [0.0, 1.0, 0.0], total).reshape(-1, 3, 3)


def as_png(picture: torch.Tensor) -> bytes:
    """A picture with values from 0 to 1 as the content of a PNG file."""
    out = io.BytesIO()
    Image.fromarray((picture * 255).round().byte().numpy()).save(out, "PNG", optimize=True)
    return out.getvalue()


def unique_corners(mesh: Mesh, places, normals) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """The numbers of each different corner, and three corner numbers for each triangle."""
    parts = {"POSITION": mesh.vertices[mesh.faces], "NORMAL": normals}
    if places is not None:
        parts["TEXCOORD_0"] = places
    table = np.concatenate([p.reshape(-1, p.shape[-1]) for p in parts.values()], axis=1)
    _, first, row = np.unique(table.round(6), axis=0, return_index=True, return_inverse=True)
    corners = {n: p.reshape(-1, p.shape[-1])[first].astype("<f4") for n, p in parts.items()}
    return corners, row.reshape(-1).astype("<u4")


def glb(mesh: Mesh, normals, places=None, texture=None, facts: dict | None = None) -> bytes:
    """The content of a .glb file. Without a texture, the object gets one calm blue."""
    corners, index = unique_corners(mesh, places, normals)
    body, views, accessors = b"", [], []

    def add(content: bytes) -> int:
        """Append bytes, and return the number of their view. Parts start at a multiple of 4."""
        nonlocal body
        views.append({"buffer": 0, "byteOffset": len(body), "byteLength": len(content)})
        body += content + b"\0" * (-len(content) % 4)
        return len(views) - 1

    for name, values in (corners | {"index": index}).items():
        view = add(values.tobytes())
        views[view]["target"] = 34963 if name == "index" else 34962  # triangles, or corners
        kind = {1: "SCALAR", 2: "VEC2", 3: "VEC3"}[1 if values.ndim == 1 else values.shape[1]]
        number = 5125 if name == "index" else 5126  # whole numbers, or decimals
        accessors.append({"bufferView": view, "componentType": number, "count": len(values),
                          "type": kind})  # fmt: skip
        if name == "POSITION":  # the standard asks for the outer box
            accessors[-1] |= {"min": values.min(0).tolist(), "max": values.max(0).tolist()}
    paint, extra = {"baseColorFactor": [0.09, 0.27, 0.67, 1.0], "metallicFactor": 0.0}, {}
    if texture is not None:
        blank = torch.zeros_like(texture[..., 3])
        pictures = (linear_to_srgb(texture[..., :3]),
                    torch.stack([blank, texture[..., 3], texture[..., 4]], -1))  # fmt: skip
        images = [{"bufferView": add(as_png(p)), "mimeType": "image/png"} for p in pictures]
        paint = {"baseColorTexture": {"index": 0}, "metallicRoughnessTexture": {"index": 1}}
        extra = {"images": images, "textures": [{"source": 0}, {"source": 1}]}
    return pack_glb(corners, accessors, views, paint, extra, body, facts or {})


def pack_glb(corners, accessors, views, paint, extra, body: bytes, facts: dict) -> bytes:
    """The text block and the byte block, each with its length and its name."""
    names = {name: i for i, name in enumerate(corners)}
    text = {
        "asset": {"version": "2.0", "generator": "flow3d-from-scratch",
                  "extras": {"generated": True} | facts},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": "object"}],
        "meshes": [{"primitives": [{"attributes": names, "indices": len(corners), "material": 0}]}],
        "materials": [{"name": "surface", "pbrMetallicRoughness": paint}],
        "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(body)}],
    } | extra  # fmt: skip
    words = json.dumps(text, separators=(",", ":")).encode()
    words += b" " * (-len(words) % 4)
    blocks = struct.pack("<II", len(words), 0x4E4F534A) + words  # the name spells "JSON"
    blocks += struct.pack("<II", len(body), 0x004E4942) + body  # and this one "BIN"
    return struct.pack("<4sII", b"glTF", 2, 12 + len(blocks)) + blocks


@register("decoder", "clean_mesh")
class CleanMesh(Decoder):
    """Marching cubes, cleanup, fewer triangles, a texture and a .glb file."""

    def __init__(self, settings):
        self.wanted, self.size = settings.decoder.faces, settings.decoder.texture
        self.facts: dict = {}  # what the last export did

    def export(self, field: Field, path: Path) -> Path:
        """Save the first shape of a field."""
        raw = grid_to_mesh(field.values[0])
        if len(raw.faces) == 0:
            raise ValueError("this shape is empty: no cell lies inside it")
        dense, repairs = cleanup(raw)
        mesh = simplify(dense, self.wanted)
        gap = surface_gap(dense, mesh) if mesh is not dense else {"average": 0.0, "worst": 0.0}
        self.facts = {"triangles before": len(dense.faces), "triangles": len(mesh.faces),
                      "average gap in %": round(gap["average"], 3),
                      "worst gap in %": round(gap["worst"], 2)}  # fmt: skip
        places = texture = None
        if field.materials(torch.zeros(1, 1, 3)) is not None:
            places, charts = self.unfold(mesh)
            texture, _ = bake(mesh, places, lambda p: field.materials(p[None])[0], self.size)
            self.facts["charts"] = charts
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(glb(mesh, corner_normals(mesh), places, texture, self.facts))
        self.facts["repairs"] = repairs
        return path

    def unfold(self, mesh: Mesh) -> tuple[np.ndarray, int]:
        """xatlas when it is installed, otherwise our own method."""
        try:
            return unwrap_with_xatlas(mesh, self.size)
        except ImportError:
            return unwrap(mesh, self.size)
