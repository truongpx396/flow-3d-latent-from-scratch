<!-- GENERATED from main.py: edit main.py, not this file -->
# From Photo to 3D on Your Computer

*Last verified: 2026-12-26.* *This chapter is a draft: it works, but no outside reader has tested it yet.*

[Run this lesson in Google Colab](https://colab.research.google.com/github/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch22_serving/main.ipynb), or on your own computer.

**In one sentence:** We load a finished model with little memory, and build a small web page that turns a photo into a 3D file on your own computer.

**Everyday analogy:** A good workshop does not need a table for every tool. You take one tool from the shelf, use it, put it back, and take the next one. And an honest shop says at the door what it can repair, and what it cannot.

## What you will build

The command `flow3d demo`. It opens a page in your browser. You drop a photo, wait a moment, turn the new shape with the mouse, and download it. No photo leaves your computer, and none is saved.

![A photo goes from the browser through our small server to the model, and a file comes back](images/overview.svg)

## At a glance

After this chapter you can:

- Calculate how much memory a model needs, and cut it without changing the result
- Warn people when a photo shows something that the model does not know
- Join all steps from the bytes of a photo to a finished 3D file
- Build a page that only your own computer can reach

| | |
|---|---|
| Read first | chapter 11, chapter 16, chapter 18 |
| Reading time | about 35 minutes |
| Computing time | about 4 minutes on a laptop without a GPU |
| In Google Colab | not measured yet |
| With the exercises | about 3 hours, or 5 hours with the full-size work on a graphics card (estimate) |
| Memory and disk | 3 GB and 0.2 GB |
| Cost | nothing, it runs on your own computer |
| Tracks | Laptop (required), Single-GPU (required), Scale-up (required), Practitioner (required) |

## How much memory does a model need?

Training needs a lot of memory, because it keeps gradients and the state of the optimizer. *Using* a model needs much less. The largest part is the weights. Each weight is one number, and a number takes 4 bytes in full precision or 2 bytes in half precision.

### Work it out on paper

A photo-to-3D model has three networks: a photo encoder with 22 million weights, a generator with 60 million, and a decoder with 30 million.

1. All weights together: 22 + 60 + 30 = 112 million.
2. In full precision: 112 million · 4 bytes = 448 million bytes, or 448 MB.
3. In half precision: 112 million · 2 bytes = 224 MB.
4. But the three networks work one after another. If only one is loaded at a time, we need space for the largest: 60 million · 2 bytes = 120 MB.

That is almost four times less than at the start. A model with 2 billion weights follows the same rule, and there it decides whether your graphics card is large enough.

On top of the weights, the network needs space for the numbers that it is working on. This part grows with the number of tokens, and with the number of shapes that you make at once. So make one shape at a time.

Now in code. One function counts, and one lends a network to the graphics card for a moment:

```python
from contextlib import contextmanager, nullcontext

import torch


def weight_bytes(model: torch.nn.Module) -> int:
    """How much memory the weights of a network need."""
    return sum(w.numel() * w.element_size() for w in model.parameters())


@contextmanager
def visit(model: torch.nn.Module, device):
    """Load a network for a moment. Afterward it waits in the normal memory again."""
    model.to(device)
    try:
        yield model
    finally:
        model.to("cpu")
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()  # give the space back to the graphics card
```

Making a shape has two steps. The generator makes a latent, and the decoder unpacks it. With `small=True`, only one of them is loaded at any time:

```python
def park(run) -> None:
    """Move both networks of a run out of the memory of the graphics card."""
    for model in (run.generator, run.autoencoder):
        with visit(model, "cpu"):
            pass


def make_shapes(run, seed: int, condition=None, count: int = 1, small: bool = False):
    """New shapes. With `small`, call `park` once before, and each network visits in turn."""
    load = visit if small else (lambda model, device: nullcontext())
    with load(run.generator, run.device):
        latent = run.new_latent(seed, count, condition)
    with load(run.autoencoder, run.device):
        return run.unpack(latent)
```

Check the paper example. PyTorch can create networks on the device "meta". They have a size, but no numbers, so even a huge one costs nothing.

```python
from flow3d.serve.memory import make_shapes, park, visit, weight_bytes

parts = {"photo encoder": 22, "generator": 60, "decoder": 30}
for name, millions in parts.items():
    with torch.device("meta"):
        parts[name] = torch.nn.Linear(1000, millions * 1000, bias=False)
full = [weight_bytes(model) / 1e6 for model in parts.values()]
half = [weight_bytes(model.half()) / 1e6 for model in parts.values()]
print(f"all together:  {sum(full):.0f} MB, half precision {sum(half):.0f} MB")
print(f"one at a time: {max(full):.0f} MB, half precision {max(half):.0f} MB")
```

Expected output:

```text
all together:  448 MB, half precision 224 MB
one at a time: 240 MB, half precision 120 MB
```

## A small model to serve

We need a model that follows photos. This is the one of chapter 11, with a shorter training. If you have a finished run already, you can use it instead: replace `train_model()` by `open_run("runs/m3-image-to-3d")`.

```python
import tempfile
import time
from pathlib import Path

from flow3d.core.pipeline import Pipeline, open_run
from flow3d.core.runs import RunFolder
from flow3d.core.settings import load

runs = tempfile.TemporaryDirectory()  # use a real folder, such as "runs", to keep the model


def train_model() -> Pipeline:
    """Train the model of this chapter, and open the finished run."""
    folder = RunFolder.create(load("configs/smoke.toml"), Path(runs.name))
    begin = time.time()
    Pipeline(folder, say=lambda text: None).run()
    print(f"trained in {(time.time() - begin) / 60:.1f} minutes")
    return open_run(folder.path, "cpu")


model = train_model()
```

Expected output:

```text
trained in 2.8 minutes
```

### Is the result really the same?

Saving memory must not change the shapes. So we make the same shapes in both ways, and compare every number:

```python
photos = model.photos("test")[:4, 0]
normal = make_shapes(model, 0, photos, 4).values
park(model)
begin = time.perf_counter()
careful = make_shapes(model, 0, photos, 4, small=True).values
difference = (normal - careful).abs().max().item()
sizes = [weight_bytes(m) / 1e6 for m in (model.generator, model.autoencoder)]
print(f"largest difference: {difference}")
print(f"weights: generator {sizes[0]:.1f} MB, autoencoder {sizes[1]:.1f} MB")
print(f"needed together {sum(sizes):.1f} MB, one at a time {max(sizes):.1f} MB")
```

Expected output:

```text
largest difference: 0.0
weights: generator 6.6 MB, autoencoder 2.3 MB
needed together 8.9 MB, one at a time 6.6 MB
```

On a laptop without a graphics card, both ways use the same memory, so nothing is saved. On a graphics card, the second way needs less, but it moves the weights for every shape. This takes a moment, so use it only when the model does not fit.

## Know what you do not know

Our model has only seen furniture. What happens with a photo of a dog? The model will not complain. It makes some piece of furniture that fits a little, and looks confident. An honest demo must tell its users *before* they trust the result.

We use two checks, because each one misses something:

1. **Before:** does the photo look like the training photos? Our photo encoder turns each photo into numbers. We look for the most similar training photos. If even these are far away, the photo is unusual.
2. **After:** does the shape fit the photo? We compare the outlines, as in chapter 18.

But how far is *too* far? We do not guess. We take photos of furniture that the model has never seen, and measure the same numbers. Then we set the limit so that 95% of these good photos pass.

```python
import torch
import torch.nn.functional as F

from flow3d.eval.image_match import outline_match, photos_shown
from flow3d.serve.memory import make_shapes
from flow3d.train.precompute import fingerprint, remember


@torch.no_grad()
def photo_features(run, photos: torch.Tensor) -> torch.Tensor:
    """What the photo encoder sees, as one long row of numbers for each photo."""
    generator = getattr(run.generator, "student", run.generator)  # a fast copy has it inside
    eye = generator.eye.to(photos.device)
    return torch.cat([eye(p).flatten(1).float() for p in photos.split(64)])


def far_away(features: torch.Tensor, facts: dict) -> torch.Tensor:
    """How far each photo is from its five most similar training photos."""
    middle, known = (facts[name].to(features) for name in ("middle", "known"))
    distance = torch.cdist(F.normalize(features - middle, dim=1), known)
    return distance.topk(5, largest=False).values.mean(dim=1).cpu()
```

Measuring the limits takes a while, so we do it once and keep the result with the run:

```python
class Unusual:
    """Notices photos that the model is not made for."""

    def __init__(self, run, small: bool = False):
        self.run, self.small = run, small
        path = run.folder.path / "demo-limits.safetensors"
        self.facts = remember(path, fingerprint(run.generator), self.measure)

    def measure(self, count: int = 64) -> dict[str, torch.Tensor]:
        """Training photos to compare with, and limits that 95% of unseen good photos pass."""
        run, photos = self.run, self.run.photos("train").flatten(0, 1)
        known = photo_features(run, photos[:: max(1, len(photos) // 1000)])  # 1,000 are enough
        facts = {"middle": known.mean(dim=0)}
        facts["known"] = F.normalize(known - facts["middle"], dim=1).half()
        unseen, pictures = run.photos("test")[:, 0], photos_shown(run, count)
        shapes = [make_shapes(run, 0, p[None], small=self.small).values[0] for p in unseen[:count]]
        fit = [outline_match(s, p)[0] for s, p in zip(shapes, pictures, strict=True)]
        far = far_away(photo_features(run, unseen), facts)
        facts["limits"] = torch.stack([far.quantile(0.95), torch.tensor(fit).quantile(0.05)])
        return {name: x.cpu() for name, x in facts.items()}

    def before(self, condition: torch.Tensor) -> torch.Tensor:
        """For each photo: is it too different from the training photos?"""
        return far_away(photo_features(self.run, condition), self.facts) > self.facts["limits"][0]

    def after(self, grid: torch.Tensor, photo: torch.Tensor) -> bool:
        """Does the new shape fit its photo too badly?"""
        return outline_match(grid, photo)[0] < self.facts["limits"][1].item()
```

Test it. We photograph seven objects that are not furniture, and also 32 new pieces of furniture. A good check warns often for the first group, and rarely for the second.

```python
from flow3d.core.conventions import cell_centers
from flow3d.core.surface import grid_to_mesh
from flow3d.models.image_guidance import photos_of
from flow3d.simple.toy_furniture import furniture_mesh, random_furniture

place = cell_centers(64)
x, y, z = place.unbind(-1)


def boxes(*sides) -> torch.Tensor:
    """Distances to a group of boxes, each given as (low corner, high corner)."""
    found = []
    for low, high in sides:
        low, high = torch.tensor(low), torch.tensor(high)
        gap = (place - (low + high) / 2).abs() - (high - low) / 2
        found.append(gap.clamp(min=0).norm(dim=-1) + gap.amax(-1).clamp(max=0))
    return torch.stack(found).amin(dim=0)


def tube(radius: float, low: float, high: float) -> torch.Tensor:
    """Distances to an upright round bar."""
    side = torch.sqrt(x**2 + z**2) - radius
    return side.maximum((y - (low + high) / 2).abs() - (high - low) / 2)


strange = {
    "ball": place.norm(dim=-1) - 0.45,
    "ring": torch.sqrt((torch.sqrt(x**2 + y**2) - 0.35) ** 2 + z**2) - 0.13,
    "bottle": tube(0.15, -0.5, 0.2).minimum(tube(0.05, 0.2, 0.5)),
    "cross": boxes(((-0.1, -0.5, -0.1), (0.1, 0.5, 0.1)), ((-0.4, 0.1, -0.1), (0.4, 0.3, 0.1))),
    "plane": boxes(((-0.5, -0.05, -0.06), (0.5, 0.05, 0.06)),
                   ((-0.1, -0.02, -0.5), (0.12, 0.02, 0.5)),
                   ((-0.5, 0.0, -0.02), (-0.4, 0.2, 0.02))),
    "dog": boxes(((-0.35, -0.05, -0.12), (0.25, 0.18, 0.12)), ((0.2, 0.1, -0.1), (0.5, 0.38, 0.1)),
                 ((-0.3, -0.4, -0.1), (-0.2, 0.0, 0.1)), ((0.1, -0.4, -0.1), (0.2, 0.0, 0.1)),
                 ((-0.5, 0.1, -0.03), (-0.3, 0.3, 0.03))),
    "car": boxes(((-0.5, -0.15, -0.2), (0.5, 0.05, 0.2)), ((-0.25, 0.05, -0.17), (0.2, 0.2, 0.17))),
}  # fmt: skip
```

Both checks, for four photos of each object:

```python
from flow3d.serve.unusual import Unusual

unusual = Unusual(model)
print("limits:", [round(limit, 2) for limit in unusual.facts["limits"].tolist()])


def warnings(meshes: list, count: int) -> list[torch.Tensor]:
    """For each mesh, the share of photos with a warning: before, after, and any of both."""
    photos = photos_of(meshes, count, 64, seed=11).flatten(0, 1)
    shapes = make_shapes(model, 0, photos, len(photos)).values
    before = unusual.before(photos)
    after = torch.tensor([unusual.after(s, p) for s, p in zip(shapes, photos, strict=True)])
    return [w.float().view(-1, count).mean(dim=1) for w in (before, after, before | after)]


found = warnings([grid_to_mesh(grid) for grid in strange.values()], 4)
print(f"{'':12}{'before':>8}{'after':>8}{'together':>10}")
for name, a, b, c in zip(strange, *found, strict=True):
    print(f"{name:12}{a:8.0%}{b:8.0%}{c:10.0%}")
objects = random_furniture(32, 77)
good = warnings([furniture_mesh(objects, i) for i in range(32)], 1)
print(f"{'furniture':12}{good[0].mean():8.0%}{good[1].mean():8.0%}{good[2].mean():10.0%}")
```

Expected output:

```text
limits: [0.73, 0.72]
              before   after  together
ball            100%      0%      100%
ring             75%     25%       75%
bottle           75%    100%      100%
cross           100%    100%      100%
plane            25%    100%      100%
dog             100%     75%      100%
car               0%      0%        0%
furniture         3%     19%       19%
```

Read the last row first: it shows how often we annoy a user with a good photo. Then look at the others. The two checks catch different objects, so together they are better than each alone. But look at the car: it never gets a warning. Our car is a low box with a smaller box on top, and to this small model, that is a perfectly good sofa.

Your table may look different, because each training gives a slightly different model. We ran this lesson on a second computer, too. There, the ball and the ring got a warning for only 25% of the photos. In return, only 3% of the good furniture photos got one, instead of 19%. This is the usual trade: a stricter limit catches more strange photos, and it also annoys more people. With four photos of each object, single rows are rough numbers anyway.

So the warning is a help, not a promise. That is why our page *always* names the kinds of objects that it knows, also without a warning.

## From a photo to a file

Now we join all steps in one class. It gets the bytes of a photo, and returns the bytes of a 3D file with a few facts. The photo is only in memory. It is never written to the disk.

People upload everything: huge pictures, text files, empty photos. Each of these must give a clear answer, and never a crash. Large photos are made smaller first, because the model looks at small pictures anyway.

```python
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
```

Reading a photo comes first:

```python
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
```

The next class does the work. A lock lets only one photo in at a time. Two photos at once would need twice the memory.

```python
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
```

Try it with a photo of a new chair. How long does everything take, from the photo to the file?

```python
import io

import numpy as np
from PIL import Image

from flow3d.core.conventions import read_mesh
from flow3d.core.pictures import make_sheet, mesh_views
from flow3d.core.show import folder, show
from flow3d.serve.demo import Maker, make_server


def photo_bytes(mesh, seed: int) -> bytes:
    """A photo of an object as a .png file in memory."""
    pixels = photos_of([mesh], 1, 256, seed)[0, 0].permute(1, 2, 0).numpy()
    file = io.BytesIO()
    Image.fromarray(pixels).save(file, "PNG")
    return file.getvalue()


maker = Maker(model)
chair = furniture_mesh(random_furniture(1, 5, ("chair",)), 0)
maker(photo_bytes(chair, 1))  # the first call is always slower
result = maker(photo_bytes(chair, 1))
print(f"from the photo to the file: {result['seconds']:.1f} s")
print({name: value for name, value in result.items() if name in ("name", "triangles", "warning")})
```

Expected output:

```text
from the photo to the file: 0.1 s
{'name': 'generated-0.glb', 'triangles': 3720, 'warning': ''}
```

## The page

This is what we build now. The picture shows `flow3d demo` with the fast model of chapter 19:

![The finished page: a photo of a green chair, and beside it the new chair in 3D with a download button](images/page.png)

Python has a small web server inside. We need only a few lines, and no other package. Safety matters here, even for a small tool:

- **Only this computer may ask.** The address 127.0.0.1 means "this machine". Other computers in your network cannot reach it at all.
- **Other web pages may not ask either.** A page from the internet, open in the same browser, could secretly send requests to our server. So we check where each request comes from.
- **Every request has limits.** We refuse files that are too large *before* we read them.

The first function answers a question with bytes and a type:

```python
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
```

Two kinds of requests exist. A "get" asks for something, such as the page. A "post" sends something, such as a photo:

```python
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
```

Now we start the server in the background, and send photos to it as a browser would. The second photo shows an object that our model does not know. The third "photo" is not a picture at all.

```python
import base64
import json
import threading
import urllib.error
import urllib.request

server = make_server(maker)
threading.Thread(target=server.serve_forever, daemon=True).start()
address = f"http://127.0.0.1:{server.server_port}"


def ask(data: bytes) -> dict:
    """Send a photo to our server, and read the answer."""
    try:
        with urllib.request.urlopen(f"{address}/make?seed=1", data) as answer:
            return json.load(answer)
    except urllib.error.HTTPError as problem:
        return json.load(problem)


dog = grid_to_mesh(strange["dog"])
answers = {
    "chair": ask(photo_bytes(chair, 2)),
    "dog": ask(photo_bytes(dog, 2)),
    "text": ask(b"hello"),
}
for name, answer in answers.items():
    print(f"{name}: {answer.get('warning') or answer.get('problem') or 'no warning'}")
```

Expected output:

```text
chair: no warning
dog: Be careful: this photo looks different from the objects that the model knows (bed, chair, lamp, shelf, sofa, stool, table). The result may be wrong.
text: this file is not a picture that we can read
```

Let us look at what came back:

```python
rows = []
for name, mesh in (("chair", chair), ("dog", dog)):
    path = folder() / f"{name}.glb"
    path.write_bytes(base64.b64decode(answers[name]["file"]))
    photo = Image.open(io.BytesIO(photo_bytes(mesh, 2))).resize((160, 160))
    views = np.asarray(mesh_views(read_mesh(path), 160)).reshape(160, 4, 160, 3).swapaxes(0, 1)
    rows.append((f"{name}: photo and new shape", np.concatenate([np.asarray(photo)[None], views])))
show(make_sheet(rows), "answers", "The model answers a photo of a dog with a piece of furniture")
server.shutdown()
server.server_close()
runs.cleanup()
```

![The model answers a photo of a dog with a piece of furniture](expected/images/answers.png)

The dog becomes a piece of furniture, and the page says that this may happen. That is the best a small model can do: a clear warning, and no false promise.

Every file also says that it was made by a model. This label is inside the file, in a field that other programs keep. Be fair: do not remove it, and do not present a generated object as a scan of a real one.

## Use it every day

```bash
uv run flow3d demo --run runs/m3-image-to-3d-fast
uv run flow3d demo --run runs/m3-image-to-3d-fast --small-memory
```

The first start takes longer, because it measures the limits for the warnings. They are saved in the run folder. Stop the page with Ctrl+C.

### How long does one photo take?

We measured two small models on a laptop without a graphics card, from the photo to the finished file. This is the middle value of eight photos:

| Model | Time for one photo |
|---|---|
| M3 from chapter 11, 25 steps | 0.16 s |
| Its fast copy from chapter 19, 4 steps | 0.11 s |
| The full-size model on a graphics card with 24 GB | Goal: under 30 s, not measured yet |

Most of this time is the decoder and the cleanup of the mesh. So the fast generator saves only a third here.

## Optional: put it online

You do not need this for the course. Our server is made for one person on one computer. It has no accounts, no queue and no protection against abuse. So never open it to the internet, and never change its address to 0.0.0.0 in a network that you share.

If you want to show your model to others, let a hosting service do the hard parts. One way is a [Hugging Face Space](https://huggingface.co/docs/hub/spaces-overview) on your own account:

1. **Check the rights.** Read the licenses of your training data and of all reused parts. The page must name them.
2. **Write a small Gradio app.** Gradio is a tool for such pages. Install it with `uv sync --group demo`. The function of the app calls our `Maker` with the bytes of the photo, and shows its warning.
3. **Start private.** A private Space is visible only to you. Try strange, huge and broken photos before anybody else does.
4. **Set limits.** Allow one photo at a time, a short queue, and a small largest size.
5. **Be honest about photos.** They now travel to a computer that is not yours. Say so on the page, do not save them, and ask people not to upload faces or private rooms.
6. **Know the price.** Free machines are slow. Rented graphics cards cost money for every hour, also when nobody uses them. Set a time after which they fall asleep.

## Before and after

| | `flow3d sample --image` (chapter 11) | `flow3d demo` |
|---|---|---|
| How to use it | One command for each photo | A page that stays open |
| Loading the model | For every photo | Once |
| A photo without furniture | No warning | Often a warning, and always the list of known objects |
| Weights on the graphics card | All networks | With `--small-memory`, only the one in use |
| Shapes for the same photo and seed | – | Exactly the same |

## The script

`script.py` turns one photo into a file without a page. This is useful when you have a whole folder of photos:

```bash
uv run python chapters/ch22_serving/script.py --run runs/m3-image-to-3d --photo chair.jpg
```

```python
import argparse
from pathlib import Path

from flow3d.core.pipeline import open_run
from flow3d.serve.demo import Maker


def main(argv: list[str] | None = None) -> Path:
    """Turn one photo into a .glb file."""
    parser = argparse.ArgumentParser(description="From one photo to one 3D file")
    parser.add_argument("--run", type=Path, required=True, help="a finished run folder")
    parser.add_argument("--photo", type=Path, required=True, help="a picture file")
    parser.add_argument("--out", type=Path, help="where the file goes")
    parser.add_argument("--seed", type=int, default=0, help="another seed gives another shape")
    parser.add_argument("--small-memory", action="store_true", help="one network at a time")
    args = parser.parse_args(argv)
    made = Maker(open_run(args.run), args.small_memory)(args.photo.read_bytes(), args.seed)
    out = args.out or args.photo.with_suffix(".glb")
    out.write_bytes(made["file"])
    print(f"written: {out} ({made['triangles']:,} triangles, {made['seconds']:.1f} s)")
    print(made["warning"] or "This photo looks like the objects that the model knows.")
    return out
```

## Pitfalls

| Symptom | Likely cause | Fix |
|---|---|---|
| "Out of memory" when the demo starts | All networks are loaded at once | Start with `--small-memory`, and close other programs that use the graphics card |
| Every photo gets a warning | Your photos differ from the training photos: background, light or distance | Use an even background, and show the whole object from slightly above |
| "This photo needs BiRefNet" | The background is not even | Install the tool with `uv sync --group photo`, or take the photo in front of a wall |
| "Port 7860 is not free" | Another program, or a second demo, uses it | Choose another number with `--port` |
| The shape is a mirror image or lies on its side in another program | That program uses other axes | See [the entry in the gallery](../../gallery/README.md#mirrored) |

## Going bigger

| | This chapter | Baseline | Pro size |
|---|---|---|---|
| Weights in memory | 9 MB | About 450 MB, or 225 MB in half precision | Several GB |
| Where the time goes | Decoder and cleanup | Generator, until you distill it | Generator, then textures |
| Users | You | You, or a private online page | Many: a queue, several machines, and people who watch them |
| Warning for strange photos | Two small checks | The same, with DINOv2 | A trained network for this task |

## Recap

- Memory for the weights is the number of weights times the bytes for each.
- Networks that work one after another can share the same space, and the result stays the same.
- A model never says "I do not know", so your program must check and warn.
- Set limits with good photos that the model has never seen, not by feeling.
- A page on 127.0.0.1 can be reached only from your own computer, and photos stay in memory.

## Quiz

Answer first, then open the explanation.

**Question 1.** A generator has 200 million weights in half precision. How much memory do the weights need?

- A. 200 MB
- B. 400 MB
- C. 800 MB

<details><summary>Show the answer</summary>

- A is wrong. That would be 1 byte for each weight.
- B is right. Half precision takes 2 bytes for each number: 200 million times 2.
- C is wrong. This is the size in full precision, with 4 bytes for each weight.

Read again: [How much memory does a model need?](#how-much-memory-does-a-model-need).

</details>

**Question 2.** When does it help to load one network at a time?

- A. Always, because it is faster
- B. Never, because the shapes change
- C. When the whole model does not fit on the graphics card

<details><summary>Show the answer</summary>

- A is wrong. It is slower, because the weights move for every shape.
- B is wrong. The shapes stay exactly the same.
- C is right. Then the largest network decides, and no longer the sum of all.

Read again: [How much memory does a model need?](#how-much-memory-does-a-model-need).

</details>

**Question 3.** Why does the demo always show the kinds of objects, even without a warning?

- A. The checks miss some strange photos
- B. The list makes the model better
- C. The warning works only for furniture

<details><summary>Show the answer</summary>

- A is right. Some strange objects look like known ones from one side. So the user must know the limits, too.
- B is wrong. The model does not read the page.
- C is wrong. It is the other way around: it should appear for photos without furniture.

Read again: [Know what you do not know](#know-what-you-do-not-know).

</details>

**Question 4.** How do we choose the limit for "this photo is unusual"?

- A. We take the largest distance that we can find
- B. 95% of good photos that the model has never seen must pass
- C. We use 0.5, because it is in the middle

<details><summary>Show the answer</summary>

- A is wrong. Then almost no photo would get a warning.
- B is right. So we know how often we annoy people with good photos: about one time in 20 for each check.
- C is wrong. Distances have their own scale. A fixed number would mean something else for every model.

Read again: [Know what you do not know](#know-what-you-do-not-know).

</details>

**Question 5.** Our server uses the address 127.0.0.1. What does that mean?

- A. Everybody in the same network can open the page
- B. The page has a password
- C. Only programs on the same computer can reach it

<details><summary>Show the answer</summary>

- A is wrong. That would happen with the address 0.0.0.0. Never use it for a demo without protection.
- B is wrong. No password is needed, because nobody else can reach the page.
- C is right. This address always means: this machine.

Read again: [The page](#the-page).

</details>

## Exercises

The tasks are in [exercises.py](exercises.py), each with a hint. Worked answers are in [solutions.py](solutions.py).

| Task | Level | What you do |
|---|---|---|
| ch22.e1 | warm-up | Calculate the memory of a model, with and without the trick |
| ch22.e2 | warm-up | Choose the right address for three wishes |
| ch22.e3 | core | Decide what to do with photos of unsupported objects |
| ch22.e4 | core | Lend networks to the graphics card, one after another |
| ch22.e5 | stretch | Make more shapes than fit into the memory at once |

## Further reading

- [Python's http.server](https://docs.python.org/3/library/http.server.html): the small web server that we use, with a warning about its limits.
- [model-viewer](https://modelviewer.dev): the part of the page that shows the 3D file.
- [glTF 2.0](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html): the format of the file, and where extra facts such as our label go.
- [Papers and tools for this course](../../docs/resources.md): more demos and viewers.

**Next:** chapter 23 puts everything together. One command trains the whole system, from shapes to a demo like this one.
