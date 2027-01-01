"""Show pictures and 3D shapes in a lesson: inside a notebook, and as files everywhere."""

import base64
import os
from pathlib import Path

import numpy as np
from PIL import Image

from flow3d.core.conventions import Mesh, write_mesh
from flow3d.core.pictures import mesh_views


def folder() -> Path:
    """Where pictures go. Contributors record the official ones into expected/images."""
    return Path(os.environ.get("FLOW3D_PICTURES", "output"))


def _notebook() -> bool:
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    return get_ipython() is not None and "IPKernelApp" in get_ipython().config


def show(picture: Image.Image | np.ndarray, name: str, words: str, exact: bool = False) -> None:
    """Save a picture as <name>.png, and display it in a notebook. `words` describe it.

    Files keep 128 colors, which is small and enough for most pictures. `exact` keeps all.
    """
    if not isinstance(picture, Image.Image):
        picture = Image.fromarray(np.asarray(picture, dtype=np.uint8))
    folder().mkdir(parents=True, exist_ok=True)
    small = picture if exact else picture.quantize(128, dither=Image.Dither.NONE)
    small.save(folder() / f"{name}.png", optimize=True)
    if _notebook():
        from IPython.display import display

        display(picture)
    print(f"[picture] {name}.png: {words}")


def show_mesh(mesh: Mesh, name: str, words: str) -> None:
    """Save a mesh as <name>.glb, and show it so that it can be turned in a notebook."""
    folder().mkdir(parents=True, exist_ok=True)
    path = write_mesh(folder() / f"{name}.glb", mesh)
    mesh_views(mesh).quantize(64, dither=Image.Dither.NONE).save(folder() / f"{name}.png")
    if _notebook():
        from html import escape

        from IPython.display import HTML, display

        from flow3d.cli.view import make_page

        page = make_page(name, path.read_bytes(), mesh)
        frame = f'<iframe srcdoc="{escape(page)}" width="100%" height="560"></iframe>'
        display(HTML(f"<div>{frame}</div>"))  # without <div>, IPython shows a warning
    print(f"[3D shape] {name}.glb: {words}")


def data_uri(content: bytes, kind: str) -> str:
    """File content as a link that needs no server."""
    return f"data:{kind};base64,{base64.b64encode(content).decode()}"
