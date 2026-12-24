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

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{name}</title>
<style>
  body {{ margin: 0; font: 16px/1.5 system-ui, sans-serif; background: #f6f6f8; color: #28282f; }}
  main {{ max-width: 60rem; margin: auto; padding: 1rem; }}
  model-viewer {{ width: 100%; height: 70vh; background: #fff; border-radius: 8px; }}
  img {{ max-width: 100%; }}
</style>
</head>
<body>
<main>
<h1>{name}</h1>
<p>{facts}</p>
<model-viewer src="data:model/gltf-binary;base64,{model}" alt="3D view of {name}"
  camera-controls auto-rotate shadow-intensity="0.6" camera-orbit="35deg 65deg auto">
</model-viewer>
<p>Drag to turn. Scroll or pinch to zoom. If the box above stays empty, use these pictures:</p>
<img src="data:image/png;base64,{picture}" alt="{name} from four sides">
</main>
<script>{script}</script>
</body>
</html>
"""


def add_options(parser: argparse.ArgumentParser) -> None:
    """Command line options."""
    parser.add_argument("file", type=Path, help="a .glb, .obj, .ply or .stl file")
    parser.add_argument("--out", type=Path, metavar="PAGE", help="where to save the page")
    parser.add_argument("--no-open", action="store_true", help="only write the page")


def write_page(source: Path, target: Path | None = None) -> Path:
    """Write the page. Everything it needs is inside this one file."""
    from flow3d.core.conventions import read_mesh, write_mesh
    from flow3d.core.pictures import mesh_views

    if not source.exists():
        raise SettingsError(f"no such file: {source}")
    if source.suffix.lower() not in (".glb", ".gltf", ".obj", ".ply", ".stl"):
        raise SettingsError(f"cannot show {source.suffix or 'this kind of'} files yet")
    mesh = read_mesh(source)
    if source.suffix.lower() == ".glb":
        model = source.read_bytes()
    else:
        with tempfile.TemporaryDirectory() as folder:
            model = write_mesh(Path(folder) / "model.glb", mesh).read_bytes()
    picture = io.BytesIO()
    mesh_views(mesh).save(picture, "PNG")
    page = PAGE.format(
        name=html.escape(source.name),
        facts=f"{len(mesh.vertices):,} corner points, {len(mesh.faces):,} triangles",
        model=base64.b64encode(model).decode(),
        picture=base64.b64encode(picture.getvalue()).decode(),
        script=VIEWER.read_text(encoding="utf-8"),
    )
    target = target or source.with_suffix(".html")
    target.write_text(page, encoding="utf-8", newline="\n")
    return target


def run(args: argparse.Namespace) -> int:
    """Write the page and open it in the browser."""
    page = write_page(args.file, args.out)
    print(f"  {page}")
    if not args.no_open:
        webbrowser.open(page.resolve().as_uri())
    return 0
