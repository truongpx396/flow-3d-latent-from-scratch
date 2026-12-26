# GENERATED from chapters/ch22_serving/main.py: edit the chapter, not this file.
"""Library code from chapters/ch22_serving. Its page explains every line."""

import base64
import io
import json
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import torch
from PIL import Image, ImageOps

import flow3d
from flow3d.core.settings import SettingsError
from flow3d.data.background import cut_out, frame, open_photo
from flow3d.models.image_guidance import condition_from_file
from flow3d.serve.memory import make_shapes, park
from flow3d.serve.unusual import Unusual

LARGEST = 20_000_000  # bytes of a photo
ASSETS = Path(flow3d.__file__).parent / "cli" / "assets"


def read_photo(data: bytes) -> torch.Tensor:
    """The object of a photo with a mask, (h, w, 4), from the bytes of a picture file."""
    try:
        picture = Image.open(io.BytesIO(data))
        if picture.width * picture.height > 60_000_000:
            raise ValueError("this picture has too many pixels: use one with at most 60 million")
        picture = ImageOps.exif_transpose(picture)  # phones save photos on their side
        picture.thumbnail((1024, 1024))
    except (OSError, SyntaxError, Image.DecompressionBombError) as problem:
        raise ValueError("this file is not a picture that we can read") from problem
    small = io.BytesIO()
    picture.save(small, "PNG")
    return cut_out(open_photo(small))


def known_kinds(run) -> list[str]:
    """The kinds of objects that a model has learned."""
    objects = getattr(run.source, "objects", None)  # toys know what they are
    return sorted(set(objects("train").names())) if objects else run.folder.report()["categories"]


class Maker:
    """Turns the bytes of a photo into the bytes of a 3D file."""

    def __init__(self, run, small: bool = False):
        if run.settings.condition.image_encoder == "none":
            raise SettingsError("this run cannot follow photos. Train one: flow3d milestone m3")
        self.run, self.small, self.busy = run, small, threading.Lock()
        self.decoder, self.kinds = run.trained_decoder("clean_mesh"), known_kinds(run)
        self.unusual = Unusual(run, small)
        if small:
            park(run)

    def warning(self, condition: torch.Tensor, grid: torch.Tensor, photo: torch.Tensor) -> str:
        """What the user should know about this result. Empty when everything looks normal."""
        strange = self.unusual.before(condition).item()
        if not strange and not self.unusual.after(grid, photo):
            return ""
        why = "looks different from" if strange else "gave a shape that does not fit well for"
        return (f"Be careful: this photo {why} the objects that the model knows "
                f"({', '.join(self.kinds)}). The result may be wrong.")  # fmt: skip

    def __call__(self, data: bytes, seed: int = 0) -> dict:
        """The file and its facts. ValueError means: the photo cannot be used."""
        with self.busy:
            begin, object_ = time.perf_counter(), read_photo(data)
            cut = io.BytesIO()
            Image.fromarray((object_ * 255).byte().numpy()).save(cut, "PNG")
            condition = condition_from_file(cut, self.run.settings, self.run.device)
            shape = make_shapes(self.run, seed, condition, small=self.small)
            with tempfile.TemporaryDirectory() as folder:  # only the new shape goes there
                file = self.decoder.export(shape, Path(folder) / "shape.glb").read_bytes()
            photo = (frame(object_, 64) * 255).round().byte()
            return {
                "file": file, "name": f"generated-{seed}.glb",
                "triangles": self.decoder.facts["triangles"],
                "warning": self.warning(condition, shape.values[0], photo),
                "seconds": time.perf_counter() - begin,
            }  # fmt: skip


class Answers(BaseHTTPRequestHandler):
    """Sends the page, and turns photos into shapes. `make_server` adds the maker."""

    maker: Maker
    timeout = 30  # seconds without a sign of life

    def log_message(self, *_) -> None:
        """Say nothing: a log could tell who made what."""

    def reply(self, code: int, kind: str, body: bytes) -> None:
        """Send one answer. The page may load nothing from the internet."""
        self.send_response(code)
        rules = "default-src 'self' 'unsafe-inline' blob: data:; frame-ancestors 'none'"
        for name, value in (("Content-Type", kind), ("Content-Length", str(len(body))),
                            ("Cache-Control", "no-store"), ("Content-Security-Policy", rules),
                            ("X-Content-Type-Options", "nosniff")):  # fmt: skip
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def say(self, code: int, facts: dict) -> None:
        """Send facts that the page can read."""
        self.reply(code, "application/json", json.dumps(facts).encode())

    def from_here(self) -> bool:
        """True when our own page, on this computer, asks."""
        port = self.server.server_port
        ours = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")  # the page that asks, if a page does
        return self.headers.get("Host") in ours and origin in {None} | {f"http://{h}" for h in ours}


class Page(Answers):
    """The two kinds of requests."""

    def do_GET(self) -> None:
        """The page, the 3D viewer, and what the model knows."""
        files = {"/": ("text/html; charset=utf-8", "demo.html"),
                 "/viewer.js": ("text/javascript", "model-viewer-umd.min.js")}  # fmt: skip
        path = urlparse(self.path).path
        if not self.from_here():
            self.say(403, {"problem": "only this computer may use the demo"})
        elif path == "/facts":
            self.say(200, {"kinds": self.maker.kinds})
        elif path in files:
            kind, name = files[path]
            self.reply(200, kind, (ASSETS / name).read_bytes())
        else:
            self.say(404, {"problem": "nothing is here"})

    def do_POST(self) -> None:
        """A photo comes in, and a 3D file goes out."""
        self.close_connection = True
        length = self.headers.get("Content-Length", "")
        if not self.from_here():
            return self.say(403, {"problem": "only this computer may use the demo"})
        if not length.isdecimal() or not 0 < int(length) <= LARGEST:
            return self.say(413, {"problem": "send one photo with at most 20 MB"})
        asked = parse_qs(urlparse(self.path).query).get("seed", ["0"])[0]
        seed = int(asked) if asked.isdecimal() else 0
        try:
            made = self.maker(self.rfile.read(int(length)), seed)
        except ValueError as problem:  # the photo cannot be used, and the text says why
            return self.say(422, {"problem": f"{problem}"})
        return self.say(200, made | {"file": base64.b64encode(made["file"]).decode()})


def make_server(maker: Maker, port: int = 0) -> ThreadingHTTPServer:
    """A server that only this computer can reach. Port 0 means: any free one."""
    return ThreadingHTTPServer(("127.0.0.1", port), type("Demo", (Page,), {"maker": maker}))
