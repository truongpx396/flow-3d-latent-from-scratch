"""flow3d view: turn a 3D file into one web page that works without the internet."""

import argparse
import base64
import html
import io
import tempfile
import webbrowser
from pathlib import Path

from flow3d.core.settings import SettingsError

VIEWER = Path(__file__).with_name("assets") / "model-viewer-umd.min.js"
SPLAT_VIEWER = VIEWER.with_name("splat-viewer.js")

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{name}</title>
<style>
  body {{ margin: 0; font: 16px/1.5 system-ui, sans-serif; background: #f6f6f8; color: #28282f; }}
  main {{ max-width: 60rem; margin: auto; padding: 1rem; }}
  model-viewer, canvas {{ width: 100%; height: 70vh; background: #fff; border-radius: 8px; }}
  img {{ max-width: 100%; }}
</style>
</head>
<body>
<main>
<h1>{name}</h1>
<p>{facts}</p>
{scene}
<p>Drag to turn. Scroll or pinch to zoom. If the box above stays empty, use these pictures:</p>
<img src="{picture}" alt="{name} from four sides">
</main>
<script>{script}</script>
</body>
</html>
"""

MESH = """<model-viewer src="{model}" alt="3D view of {name}"
  camera-controls auto-rotate shadow-intensity="0.6" camera-orbit="35deg 65deg auto">
</model-viewer>"""

SPLATS = """<canvas id="splats" role="img" aria-label="3D view of {name}"
  style="touch-action: none; cursor: grab"></canvas>
<script type="text/plain" id="data">{numbers}</script>"""


def add_options(parser: argparse.ArgumentParser) -> None:
    """Command line options."""
    parser.add_argument("file", type=Path, help="a .glb, .obj, .ply or .stl file, or splats")
    parser.add_argument("--out", type=Path, metavar="PAGE", help="where to save the page")
    parser.add_argument("--no-open", action="store_true", help="only write the page")


def fill_page(name: str, facts: str, scene: str, picture, script: Path) -> str:
    """The page as text, with everything it needs inside."""
    from flow3d.core.show import data_uri

    content = io.BytesIO()
    picture.save(content, "PNG")
    return PAGE.format(
        name=html.escape(name),
        facts=facts,
        scene=scene,
        picture=data_uri(content.getvalue(), "image/png"),
        script=script.read_text(encoding="utf-8"),
    )


def make_page(name: str, model: bytes, mesh) -> str:
    """The page of a mesh. `model` is the content of a .glb file."""
    from flow3d.core.pictures import mesh_views
    from flow3d.core.show import data_uri

    facts = f"{len(mesh.vertices):,} corner points, {len(mesh.faces):,} triangles"
    scene = MESH.format(model=data_uri(model, "model/gltf-binary"), name=html.escape(name))
    return fill_page(name, facts, scene, mesh_views(mesh), VIEWER)


def holds_splats(source: Path) -> bool:
    """True for a .ply file with Gaussian splats instead of triangles."""
    if source.suffix.lower() != ".ply":
        return False
    with open(source, "rb") as file:
        return b"property float f_dc_0" in file.read(4096)


def make_splat_page(source: Path) -> str:
    """The page of a splat file."""
    from flow3d.models.splats.export_ply import read_splats  # built in chapter 17
    from flow3d.models.splats.render import numbers_for_viewer, splat_views

    splats = read_splats(source)
    numbers = base64.b64encode(numbers_for_viewer(splats)).decode()
    scene = SPLATS.format(numbers=numbers, name=html.escape(source.name))
    facts = f"{len(splats):,} splats"
    return fill_page(source.name, facts, scene, splat_views(splats), SPLAT_VIEWER)


def write_page(source: Path, target: Path | None = None) -> Path:
    """Write the page. Everything it needs is inside this one file."""
    from flow3d.core.conventions import read_mesh, write_mesh

    if not source.exists():
        raise SettingsError(f"no such file: {source}")
    if source.suffix.lower() not in (".glb", ".gltf", ".obj", ".ply", ".stl"):
        raise SettingsError(f"cannot show {source.suffix or 'this kind of'} files yet")
    target = target or source.with_suffix(".html")
    if holds_splats(source):
        target.write_text(make_splat_page(source), encoding="utf-8", newline="\n")
        return target
    mesh = read_mesh(source)
    if source.suffix.lower() == ".glb":
        model = source.read_bytes()
    else:
        with tempfile.TemporaryDirectory() as folder:
            model = write_mesh(Path(folder) / "model.glb", mesh).read_bytes()
    target.write_text(make_page(source.name, model, mesh), encoding="utf-8", newline="\n")
    return target


def run(args: argparse.Namespace) -> int:
    """Write the page and open it in the browser."""
    page = write_page(args.file, args.out)
    print(f"  {page}")
    if not args.no_open:
        webbrowser.open(page.resolve().as_uri())
    return 0
