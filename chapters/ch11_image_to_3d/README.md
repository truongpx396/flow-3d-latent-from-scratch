<!-- GENERATED from main.py: edit main.py, not this file -->
# From a Photo to a 3D Shape

*Last verified: 2026-12-25.* *This chapter is a draft: it works, but no outside reader has tested it yet.*

[Run this lesson in Google Colab](https://colab.research.google.com/github/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch11_image_to_3d/main.ipynb), or on your own computer.

**In one sentence:** We show a photo to the flow model at every step, so that it makes the piece of furniture in the photo and not just any piece.

**Everyday analogy:** A sculptor works from one photo. The front is copied. The back is a good guess, based on all the furniture they have seen before.

## What you will build

Milestone M3: one photo goes in, and a 3D mesh comes out. You train everything yourself on a laptop. At the end, you try it with real photos.

![A photo becomes tokens, and the flow model looks at them in every step](images/overview.svg)

## At a glance

After this chapter you can:

- Clean and frame any photo, so that it looks like the training photos
- Turn a photo into tokens, with your own encoder and with a reused one
- Guide a flow model with a photo, and choose the strength
- Prove that a model looks at the photo
- Explain why the hidden side is a guess, and why real photos are harder

| | |
|---|---|
| Read first | chapter 04, chapter 08, chapter 10 |
| Reading time | about 60 minutes |
| Computing time | about 6 minutes on a laptop without a GPU |
| In Google Colab | 6 to 20 minutes, measured with a T4 |
| With the exercises | about 3.5 hours, or 7 hours with the full-size work on a graphics card (estimate) |
| Memory and disk | 3 GB and 0.1 GB |
| Cost | nothing, it runs on your own computer |
| Tracks | Laptop (required), Single-GPU (required), Scale-up (required), Practitioner (required) |

## The problem

The generator of chapter 10 makes good furniture, but you cannot order anything. You get whatever the noise decides.

We already know one way to steer a model. In chapter 04 we gave it a label, such as "chair". But there are millions of chairs. A photo says much more than a word: how high the back is, how thick the legs are, and whether there are arms.

Three things are new in this chapter:

1. A photo must be cleaned, so that only the object is left.
2. A photo must become tokens that the flow model can look at.
3. A dial decides how strictly the model follows the photo.

### Work it out on paper

Start with the dial. It is the **guidance** of chapter 04. In every step we ask the model twice, once with the photo and once without. Say the arrow for one number is 2 without the photo and 5 with it. So the photo adds 3.

- Strength 0: 2 + 0 · 3 = 2. The photo is ignored.
- Strength 1: 2 + 1 · 3 = 5. This is the normal arrow.
- Strength 3: 2 + 3 · 3 = 11. The model exaggerates everything that the photo changes.

```python
import torch

without, with_photo = torch.tensor(2.0), torch.tensor(5.0)
for strength in (0, 1, 3):
    print(f"strength {strength}: {without + strength * (with_photo - without):.0f}")
```

Expected output:

```text
strength 0: 2
strength 1: 5
strength 3: 11
```

To ask without a photo, the model must know what "no photo" means. So during training, we hide the photo in 10% of all cases. A learned set of tokens takes its place.

## Photos to learn from

We need pairs: a photo and the shape in it. For our toys, we can take the photos ourselves, with the small renderer from the first part.

But there is a danger. If all training photos are blue and lit from the left, the model learns "furniture is blue and lit from the left". Then a real photo of a red chair confuses it. The cure is variety. Each photo gets its own camera angle, color and light.

```python
from pathlib import Path

import torch
import torch.nn as nn

from flow3d.core.device import seeded
from flow3d.core.settings import Settings, SettingsError
from flow3d.core.stages import GridField, Latent, register
from flow3d.data.background import cut_out, frame, open_photo
from flow3d.flow.sampler import euler
from flow3d.geometry.render import render
from flow3d.models.vecset_flow import VecSetFlow
from flow3d.nn.image_encoder import (
    SIZES,
    WIDTHS,
    Features,
    TinyImageEncoder,
    encode_photos,
    load_dino,
)
from flow3d.train.precompute import fingerprint, remember

WIDE = 75.0  # the camera moves up to this many degrees to the left and to the right


def photos_of(meshes: list, count: int, size: int, seed: int) -> torch.Tensor:
    """Photos with random views, colors and light: bytes (shapes, count, 3, size, size)."""
    random, photos = seeded(seed, 41), []
    for mesh in meshes:
        for _ in range(count):
            turn, tilt, light, *color = torch.rand(6, generator=random).tolist()
            paint = tuple(int(40 + 200 * c) for c in color)
            view = {"turn": WIDE * (2 * turn - 1), "tilt": 5 + 30 * tilt, "color": paint}
            drawn = render(mesh, size + size // 4, **view)
            picture = (drawn["color"] * (0.7 + 0.6 * light)).clamp(0, 1)
            mask = drawn["mask"][..., None].float()
            photos.append(frame(torch.cat([picture, mask], dim=-1), size))
    return (torch.stack(photos).unflatten(0, (-1, count)) * 255).round().byte()
```

The function `frame` comes from the next section. It cuts every photo to the same format.

## Only the object, please

A photo shows more than the object: a wall, a floor, a cat. Our training photos have none of this, so the model does not know what to do with it. We remove the background first.

There are three cases, from easy to hard:

| The photo has | What we do |
|---|---|
| A ready-made mask, as many PNG files do | Use it |
| An even background, as in a catalog | Start at the border, and remove everything that has the same color and is connected |
| A room, a garden, a cat | Ask a trained network, called BiRefNet |

"Connected" is the important word in the second case. A white cushion on a white background must stay, because the chair surrounds it.

```python
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from skimage.measure import label

GREY, FILL = 0.5, 0.87  # the new background, and how much of the picture the object fills


def open_photo(path: Path) -> torch.Tensor:
    """A picture file as numbers from 0 to 1, (h, w, 3), or (h, w, 4) with a mask."""
    picture = ImageOps.exif_transpose(Image.open(path))  # phones save photos on their side
    has_mask = "A" in picture.getbands() or "transparency" in picture.info
    return torch.from_numpy(np.array(picture.convert("RGBA" if has_mask else "RGB"))) / 255


def border_colors(picture: torch.Tensor) -> torch.Tensor:
    """All pixels on the border, (count, 3)."""
    sides = [picture[0], picture[-1], picture[:, 0], picture[:, -1]]
    return torch.cat(sides)[:, :3]


def border_mask(picture: torch.Tensor, tolerance: float = 0.06) -> torch.Tensor:
    """True for the object in front of an even background, (h, w)."""
    background = border_colors(picture).median(dim=0).values
    similar = (picture[..., :3] - background).abs().amax(dim=-1) < tolerance
    areas = torch.from_numpy(label(similar.numpy(), connectivity=1))
    at_border = torch.cat([areas[0], areas[-1], areas[:, 0], areas[:, -1]]).unique()
    return ~(torch.isin(areas, at_border) & similar)
```

For the hard case we reuse a trained network, [BiRefNet](https://github.com/ZhengPeng7/BiRefNet). Building one is a project of its own, and it would not teach you anything about 3D. It is one of only two parts that this project takes from others. Its license allows commercial use.

The lesson does not download it. When you want it, install one more package with `uv sync --group photo`. The file has 224 MB, and it is fetched on first use.

```python
def ask_birefnet(picture: torch.Tensor) -> torch.Tensor:
    """How sure the network is that a pixel belongs to the front object, (h, w)."""
    try:
        import onnxruntime
    except ImportError as problem:
        raise ValueError(
            "the background is not even, so this photo needs BiRefNet. "
            "Use a photo in front of a plain wall, or run: uv sync --group photo"
        ) from problem
    from flow3d.core.download import reused_part

    network = onnxruntime.InferenceSession(str(reused_part("background_remover")))
    x = picture[..., :3].permute(2, 0, 1)[None]
    x = F.interpolate(x, (1024, 1024), mode="bilinear", antialias=True)
    mean, spread = torch.tensor([0.485, 0.456, 0.406]), torch.tensor([0.229, 0.224, 0.225])
    x = (x - mean[:, None, None]) / spread[:, None, None]
    answer = torch.from_numpy(network.run(None, {"input_image": x.numpy()})[0])
    small = F.interpolate(answer, picture.shape[:2], mode="bilinear", antialias=True)
    return small[0, 0].sigmoid()


def cut_out(picture: torch.Tensor, tool: str = "auto") -> torch.Tensor:
    """The picture with a mask, (h, w, 4). tool: "auto", "plain" or "birefnet"."""
    if picture.shape[-1] == 4 and picture[..., 3].min() < 0.5:
        return picture  # it has a mask already
    border = border_colors(picture)
    even = ((border - border.median(dim=0).values).abs().amax(dim=-1) < 0.06).float().mean() > 0.8
    if tool == "plain" and not even:
        raise ValueError("the background is not even, so this photo needs BiRefNet")
    if tool == "birefnet" or not even:
        mask = ask_birefnet(picture)
    else:
        mask = border_mask(picture).float()
    return torch.cat([picture[..., :3], mask[..., None]], dim=-1)
```

### The same frame for every photo

One more difference can confuse the model. In one photo the chair fills the picture, and in another it stands far away in a corner. So we find the object with the help of its mask, move it to the center, and scale it. It always fills 87% of the picture, on a grey background.

Training photos and real photos go through this same function. That is the best protection against surprises.

```python
def frame(picture: torch.Tensor, size: int) -> torch.Tensor:
    """A cut-out (h, w, 4) in the middle of a grey square, (3, size, size)."""
    rows, columns = torch.where(picture[..., 3] > 0.5)
    if len(rows) == 0:
        raise ValueError("the mask is empty: no object was found in this photo")
    part = picture[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1]
    high, wide = part.shape[:2]
    side = max(high, wide, round(max(high, wide) / FILL))
    square = torch.full((side, side, 3), GREY)
    top, left = (side - high) // 2, (side - wide) // 2
    mask = part[..., 3:]
    square[top : top + high, left : left + wide] = part[..., :3] * mask + GREY * (1 - mask)
    x = square.permute(2, 0, 1)[None]
    return F.interpolate(x, (size, size), mode="bilinear", antialias=True)[0].clamp(0, 1)
```

Let us look at all of it. The first row shows training photos of our toys. The second row shows real photos from a shop catalog, and the third row shows what is left of them. The last photo was taken in a room. We cut it out with BiRefNet beforehand, and saved the result as a PNG file with a mask.

The photos come from Amazon Berkeley Objects, under the license CC BY 4.0. The [credits](photos/CREDITS.md) name every file.

```python
import numpy as np

from flow3d.core.pictures import BLUE, make_sheet, shade
from flow3d.core.pictures import GREY as GREY_PAINT
from flow3d.core.settings import load
from flow3d.core.show import show
from flow3d.simple.toy_furniture import ToyFurniture

settings = load("configs/smoke.toml")
toys = ToyFurniture(settings)


def tiles(photos: torch.Tensor, size: int = 128) -> np.ndarray:
    """Photos (count, 3, h, w) with numbers from 0 to 1 as tiles for a sheet."""
    large = F.interpolate(photos.float(), (size, size), mode="nearest")
    return (large.permute(0, 2, 3, 1) * 255).round().byte().numpy()


NAMES = ["chair.jpg", "stool.jpg", "table.jpg", "lamp.jpg", "shelf.jpg", "sofa.jpg", "room.jpg"]
real = [open_photo(Path("photos") / name) for name in NAMES]
cut = [open_photo(Path("photos/room_cut.png")) if n == "room.jpg" else cut_out(photo, "plain")
       for n, photo in zip(NAMES, real, strict=True)]  # fmt: skip
framed = torch.stack([frame(c, 64) for c in cut])
whole = torch.ones(1)
as_is = torch.stack([frame(torch.cat([r, torch.ones(*r.shape[:2], 1)], -1), 128) for r in real])
examples = photos_of(toys.meshes("test")[:7], count=1, size=64, seed=0)[:, 0] / 255
rows = [("training photos", tiles(examples)), ("real photos", tiles(as_is))]
rows += [("cut out and framed", tiles(framed))]
show(make_sheet(rows), "photos", "Training photos, real photos, and the real photos after cleaning")
```

![Training photos, real photos, and the real photos after cleaning](expected/images/photos.png)

At 64 × 64 pixels, the photos are coarse. This is enough for toys, and it keeps the training short.

Now look closely at the stool and the shelf. White is left between their legs and boards! This background is enclosed by the object, so our rule keeps it, like a white cushion. The simple rule cannot tell the two apart. BiRefNet can, as the last photo shows. BiRefNet has a limit of its own: it keeps everything in the front. If a table stands next to the chair, you get both.

## Photos become tokens

The flow model works with tokens, so the photo must become tokens too. We cut it into 8 × 8 patches, and a small network turns each patch into one token. Every token also gets a position, because in a photo the place matters: up is up.

Our tiny version starts from random weights. It learns together with the flow model and gets no lessons of its own. If a better look at the photo gives better arrows, the image encoder improves.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# Pixels along each side of a photo, and how many numbers each token of a finished encoder has.
SIZES = {"scratch:tiny": 64, "reused:dinov2-small": 224, "reused:dinov2-base": 224}
WIDTHS = {"reused:dinov2-small": 384, "reused:dinov2-base": 768}


class TinyImageEncoder(nn.Module):
    """Photos (batch, 3, 64, 64) as bytes to 64 tokens. Trained together with the generator."""

    count = 64

    def __init__(self, width: int):
        super().__init__()
        self.width = width
        steps = []
        for a, b in ((3, 32), (32, 64)):
            steps += [nn.Conv2d(a, b, 4, stride=2, padding=1), nn.GELU(), nn.GroupNorm(4, b)]
        self.net = nn.Sequential(*steps, nn.Conv2d(64, width, 4, stride=2, padding=1))
        self.place = nn.Parameter(0.02 * torch.randn(1, self.count, width))
        self.norm = nn.LayerNorm(width)

    def forward(self, photo: torch.Tensor) -> torch.Tensor:
        """One token for each part of 8 x 8 pixels, (batch, 64, width)."""
        x = self.net(photo.float() / 127.5 - 1)
        return self.norm(x.flatten(2).transpose(1, 2) + self.place)
```

## A ready-made eye

For real photos, our tiny encoder is too weak. It has seen only toys. To learn wood, leather, shadows and glass, it would need millions of photos.

So for the full-size run we reuse a trained network, DINOv2 from Meta. It has learned from 142 million pictures what belongs together in a photo. Its license, Apache 2.0, allows commercial use. This is the second of the two parts that we take from others. Almost every open image-to-3D model does the same.

There is nothing new inside. It is a transformer like yours: patches with positions go in, and blocks with attention follow. So we write it ourselves and load only the weights.

```python
class DinoBlock(nn.Module):
    """One transformer block of DINOv2: look, then think, each with a learned scale."""

    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width, eps=1e-6), nn.LayerNorm(width, eps=1e-6)
        self.query, self.key, self.value = (nn.Linear(width, width) for _ in range(3))
        self.join = nn.Linear(width, width)
        self.fc1, self.fc2 = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)
        self.scale1, self.scale2 = (nn.Parameter(torch.ones(width)) for _ in range(2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, tokens, width)."""
        y = self.norm1(x)
        q, k, v = (
            part(y).unflatten(-1, (self.heads, -1)).transpose(1, 2)
            for part in (self.query, self.key, self.value)
        )
        seen = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)
        x = x + self.scale1 * self.join(seen)
        return x + self.scale2 * self.fc2(F.gelu(self.fc1(self.norm2(x))))
```

Two details in the next cell matter.

First, the colors. The network was trained with colors that have an average of zero. If you forget this step, no error appears, but the features are poor. In [lab 3](../../labs/lab3_photo_to_3d/README.md) you hunt for another mistake with such a scale.

Second, the size. The network gives 16 × 16 patches. We average each group of 2 × 2 and keep 8 × 8. This makes the saved features four times smaller, and the flow model faster.

```python
class DinoEncoder(nn.Module):
    """Photos (batch, 3, 224, 224) as bytes to 65 tokens with 384 numbers, or 768 for "base"."""

    def __init__(self, width: int = 384, layers: int = 12, heads: int = 6):
        super().__init__()
        self.patches = nn.Conv2d(3, width, 14, stride=14)
        self.whole = nn.Parameter(torch.zeros(1, 1, width))  # collects facts about all of it
        self.registers = nn.Parameter(torch.zeros(1, 4, width))  # scrap paper of the network
        self.place = nn.Parameter(torch.zeros(1, 37 * 37 + 1, width))
        self.layers = nn.ModuleList(DinoBlock(width, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(width, eps=1e-6)

    def forward(self, photo: torch.Tensor) -> torch.Tensor:
        """One token for the whole photo, then 8 x 8 tokens for its parts."""
        mean = torch.tensor([0.485, 0.456, 0.406], device=photo.device)[:, None, None]
        spread = torch.tensor([0.229, 0.224, 0.225], device=photo.device)[:, None, None]
        x = self.patches((photo.float() / 255 - mean) / spread)
        grid = self.place[:, 1:].transpose(1, 2).unflatten(2, (37, 37))
        x = x + F.interpolate(grid, x.shape[-2:], mode="bicubic", antialias=True)
        whole = self.whole + self.place[:, :1]
        extra = torch.cat([whole, self.registers], dim=1).expand(len(x), -1, -1)
        tokens = torch.cat([extra, x.flatten(2).transpose(1, 2)], dim=1)
        for layer in self.layers:
            tokens = layer(tokens)
        tokens = self.norm(tokens)
        parts = tokens[:, extra.shape[1] :].transpose(1, 2).unflatten(2, x.shape[-2:])
        parts = F.avg_pool2d(parts, 2).flatten(2).transpose(1, 2)
        return torch.cat([tokens[:, :1], parts], dim=1)
```

When the tokens were saved beforehand, a tiny stand-in takes the place of the image encoder.

```python
class Features(nn.Module):
    """Stands in for an image encoder when its tokens were saved beforehand."""

    def __init__(self, count: int = 65, width: int = 384):
        super().__init__()
        self.count, self.width, self.norm = count, width, nn.LayerNorm(width)

    def forward(self, saved: torch.Tensor) -> torch.Tensor:
        """Bring saved tokens (batch, count, width) to an even scale."""
        return self.norm(saved.float())
```

The published file uses other names for the weights. So we translate the names. DINOv2 never changes during our training, so its tokens are worked out only once and saved, as in chapter 08.

```python
NEW_NAMES = {
    "embeddings.patch_embeddings.projection": "patches",
    "embeddings.cls_token": "whole",
    "embeddings.register_tokens": "registers",
    "embeddings.position_embeddings": "place",
    "encoder.layer.": "layers.",
    "attention.attention.": "",
    "attention.output.dense": "join",
    "layer_scale1.lambda1": "scale1",
    "layer_scale2.lambda1": "scale2",
    "mlp.": "",
    "layernorm.": "norm.",
}


PARTS = {"reused:dinov2-small": "image_encoder", "reused:dinov2-base": "image_encoder_base"}


def load_dino(device="cpu", name: str = "reused:dinov2-small") -> DinoEncoder:
    """DINOv2 with its published weights. The first call downloads 88 MB, or 346 MB for "base"."""
    from safetensors.torch import load_file

    from flow3d.core.download import reused_part

    weights = {}
    for old, values in load_file(str(reused_part(PARTS[name]))).items():
        for theirs, ours in NEW_NAMES.items():
            old = old.replace(theirs, ours)
        weights[old] = values
    weights.pop("embeddings.mask_token")  # only its own training needs this
    model = DinoEncoder(WIDTHS[name], heads=WIDTHS[name] // 64)
    model.load_state_dict(weights)
    return model.eval().requires_grad_(False).to(device)


@torch.no_grad()
def encode_photos(model: DinoEncoder, photos: torch.Tensor, batch: int = 64) -> torch.Tensor:
    """Tokens of many photos (count, 3, 224, 224), as small fp16 numbers."""
    device = model.whole.device
    return torch.cat([model(p.to(device)).half().cpu() for p in photos.split(batch)])
```

## The generator with a photo

Now we join the parts. The generator of chapter 10 already has a slot for other tokens. In every block, each vector looks at the photo and takes what it needs. This is **cross-attention**, as in chapter 05.

```python
def follow(without: torch.Tensor, with_photo: torch.Tensor, strength: float) -> torch.Tensor:
    """The arrow without a photo, plus `strength` times what the photo adds."""
    return without + strength * (with_photo - without)
```

In training, `loss` hides some photos. When we make shapes, `sample` asks twice in every step and combines the two arrows.

```python
@register("generator", "photo_flow")
class PhotoFlow(VecSetFlow):
    """Flow matching on sets of vectors, guided by a photo."""

    def __init__(self, settings: Settings):
        name, width = settings.condition.image_encoder, settings.generator.width
        if name == "none":
            raise SettingsError("generator 'photo_flow' needs condition.image_encoder")
        tiny = name.startswith("scratch:")
        eye = TinyImageEncoder(width) if tiny else Features(width=WIDTHS[name])
        super().__init__(settings, other=eye.width)
        self.eye = eye
        self.nothing = nn.Parameter(torch.zeros(1, eye.count, eye.width))  # means "no photo"
        self.drop_rate, self.strength = settings.condition.drop_rate, settings.sample.guidance

    def loss(self, latent: Latent, condition: torch.Tensor | None = None) -> torch.Tensor:
        """The usual loss. A share of the photos is hidden."""
        seen = self.nothing.expand(len(latent), -1, -1)
        if condition is not None:
            hide = torch.rand(len(latent), device=seen.device) < self.drop_rate
            seen = torch.where(hide[:, None, None], seen, self.eye(condition))
        return super().loss(latent, seen)

    def sample(self, condition: torch.Tensor | None, seed: int, count: int = 1) -> Latent:
        """New sets for one photo, or for one photo each. None means without any photo."""
        noise = torch.randn(count, self.count, self.channels, generator=seeded(seed, 3))
        noise = noise.to(self.nothing.device)
        nothing = self.nothing.expand(count, -1, -1)
        if condition is None:
            return Latent(euler(self.velocity, noise, self.steps, nothing))
        photo = self.eye(condition.to(noise.device)).expand(count, -1, -1)

        def arrow(x: torch.Tensor, t: torch.Tensor, _=None) -> torch.Tensor:
            """Ask twice at once, with and without the photo."""
            both = self.velocity(torch.cat([x, x]), torch.cat([t, t]), torch.cat([photo, nothing]))
            with_photo, without = both.chunk(2)
            return follow(without, with_photo, self.strength)

        return Latent(euler(arrow, noise, self.steps))
```

The last piece prepares the photos of all shapes for the pipeline. For the tiny encoder it hands over the pixels. For DINOv2 it hands over the saved tokens.

```python
def conditions(source, shapes: GridField, split: str, settings: Settings, device) -> torch.Tensor:
    """Photos of all shapes, ready for the generator: (shapes, photos of each, ...)."""
    name, size = settings.condition.image_encoder, SIZES[settings.condition.image_encoder]
    count = 4 if split == "train" else 2
    if "views" in shapes.extra:  # a data pack brings its own photos, with masks
        views = shapes.extra["views"][:, :count]
        count = views.shape[1]  # a pack may have fewer
        views = views.flatten(0, 1)
        photos = [(frame(v.float() / 255, size) * 255).round().byte() for v in views]
        photos = torch.stack(photos).unflatten(0, (-1, count))
    else:
        photos = photos_of(source.meshes(split), count, size, settings.run.seed + len(split))
    if name.startswith("scratch:"):
        return photos.to(device)
    encoder = load_dino(device, name)
    key, flat = fingerprint(encoder, photos), photos.flatten(0, 1)
    path = Path(f"output/features/{split}-{key}.safetensors")
    saved = remember(path, key, lambda: {"tokens": encode_photos(encoder, flat)})["tokens"]
    return saved.unflatten(0, (-1, count)).to(device)


def condition_from_file(path, settings: Settings, device, tool: str = "auto") -> torch.Tensor:
    """One photo of your own, cleaned and framed like the training photos."""
    name = settings.condition.image_encoder
    photo = (frame(cut_out(open_photo(path), tool), SIZES[name]) * 255).round().byte()[None]
    if name.startswith("scratch:"):
        return photo.to(device)
    return encode_photos(load_dino(device, name), photo).to(device)
```

## Train it

One settings file joins the parts of chapters 08 to 11. The pipeline trains the autoencoder first and then the generator. In a terminal, `uv run flow3d milestone m3` does the same and also writes a report.

```python
import tempfile
import time

from flow3d.core.pipeline import Pipeline
from flow3d.core.runs import RunFolder

runs = tempfile.TemporaryDirectory()
pipeline = Pipeline(RunFolder.create(settings, Path(runs.name)), say=lambda text: None)
start = time.perf_counter()
pipeline.train_autoencoder()
print(f"autoencoder: {time.perf_counter() - start:.0f} s")
start = time.perf_counter()
pipeline.train_generator()
print(f"photos and generator: {time.perf_counter() - start:.0f} s")
log = [e["loss"] for e in pipeline.folder.read_log() if e["stage"] == "generator"]
print(f"loss {log[0]:.2f} -> {log[-1]:.2f}")
```

Expected output:

```text
autoencoder: 120 s
photos and generator: 105 s
loss 1.64 -> 0.48
```

## Look at the results

These photos show toys that the model has never seen. The second row shows the true shapes, and the third row shows what the model made from the photo alone.

```python
from flow3d.core.metrics import overlap

model, truth = pipeline.generator, pipeline.items("test").values
photos = pipeline.photos("test")[:, 0]


@torch.no_grad()
def make(photos: torch.Tensor, strength: float = 2.0, seed: int = 0) -> torch.Tensor:
    """One shape for each photo, as distance grids."""
    model.strength = strength
    return pipeline.sample(seed, len(photos), photos)[0].values


made = make(photos)
rows = [("unseen photos", tiles(photos[:8].cpu() / 255, 110)),
        ("true shapes", shade(truth[:8], 110, color=GREY_PAINT)),
        ("made from the photo", shade(made[:8], 110, color=BLUE))]
show(make_sheet(rows), "from_photos", "Unseen photos, the true shapes, and what the model made")
right = overlap(made, truth).mean().item()
wrong = overlap(made, truth.roll(1, dims=0)).mean().item()
print(f"overlap with the shape in the photo: {right:.2f}")
print(f"overlap with the shape in another photo: {wrong:.2f}")
```

![Unseen photos, the true shapes, and what the model made](expected/images/from_photos.png)

Expected output:

```text
overlap with the shape in the photo: 0.54
overlap with the shape in another photo: 0.16
```

The second number is important. A model that ignores the photo would also reach some overlap by luck. Only the gap between the two numbers proves that it looks.

## The dial: match against variety

Now we turn the dial. For each strength, we measure two things:

- **Match:** how well does the shape fit the photo?
- **Variety:** how different are three shapes from the same photo, with different noise? Zero means that all three are equal.

```python
from flow3d.core.metrics import pieces

print("strength   match   variety   in one piece")
rows, dial = [("photo", tiles(photos[:8].cpu() / 255, 110))], {}
for strength in (0, 1, 2, 4, 8):
    three = [make(photos, strength, seed) for seed in (0, 1, 2)]
    match = sum(overlap(g, truth).mean().item() for g in three) / 3
    pairs = ((0, 1), (0, 2), (1, 2))
    variety = 1 - sum(overlap(three[a], three[b]).mean().item() for a, b in pairs) / 3
    whole = sum(pieces(g) == 1 for g in three[0]) / len(photos)
    dial[strength] = (match, variety, whole)
    print(f"{strength:8} {match:7.2f} {variety:9.2f} {whole:14.0%}")
    rows.append((f"strength {strength}", shade(three[0][:8], 110, color=BLUE)))
show(make_sheet(rows), "strengths", "The same photos and the same noise with five strengths")
```

Expected output:

```text
strength   match   variety   in one piece
       0    0.11      0.82            88%
       1    0.51      0.50            92%
       2    0.54      0.38            94%
       4    0.56      0.29            94%
       8    0.56      0.23            92%
```

![The same photos and the same noise with five strengths](expected/images/strengths.png)

Read the table from top to bottom:

- At strength 0, the photo is ignored. The shapes are varied and good, but they are not what you ordered.
- From 1 to 4, the match still grows a little, and the variety falls by almost half.
- From 4 to 8, the match no longer grows, but the variety keeps falling. We pay and get nothing.

So the dial is a trade. More strength means less surprise, and from some point on it buys nothing. Much higher values even tear the shapes apart, because the arrows get far too long. Start with 2, and look at several seeds before you turn it.

## The hidden side is a guess

A photo shows one side. Nobody can know the other side, and neither can the model. It fills the gap with what it has learned.

Let us make this visible. We photograph every unseen toy from the front and make three shapes from each photo. Then we compare their outlines. Seen from the front, the three should agree, because the photo shows it. Seen from the side, they have more freedom.

```python
from flow3d.geometry.render import render as draw


def front_photo(mesh) -> torch.Tensor:
    """A photo taken from straight ahead."""
    view = draw(mesh, 80, turn=0.0, tilt=8.0, color=(150, 110, 70))
    return frame(torch.cat([view["color"], view["mask"][..., None].float()], dim=-1), 64)


front = torch.stack([front_photo(m) for m in toys.meshes("test")])
sent = (front * 255).round().byte().to(pipeline.device)
tries = [make(sent, 1.0, seed) for seed in range(3)]
agree = {}
for name, axis in (("front", 3), ("side", 1)):
    outlines = [(g < 0).any(dim=axis).flatten(1) for g in tries]
    pairs = [(outlines[a], outlines[b]) for a, b in ((0, 1), (0, 2), (1, 2))]
    each = [(a & b).sum(1) / (a | b).sum(1).clamp(min=1) for a, b in pairs]
    agree[name] = sum(e.mean().item() for e in each) / 3
    print(f"outlines from the {name}: overlap between tries {agree[name]:.2f}")
rows = [("photo from the front", tiles(front[:8], 110))]
for i, grids in enumerate(tries):
    rows.append((f"try {i + 1}, seen from the side", shade(grids[:8], 110, turn=80, color=BLUE)))
show(make_sheet(rows), "hidden", "Front photos, and three tries for each, seen from the side")
```

Expected output:

```text
outlines from the front: overlap between tries 0.75
outlines from the side: overlap between tries 0.65
```

![Front photos, and three tries for each, seen from the side](expected/images/hidden.png)

Remember this when you show results to others. A mesh looks complete and exact from all sides, and half of it is invented. For a game this is fine. For a spare part or a medical model, it is not.

## Before and after

How much do the cut-out and the frame matter? We take the same unseen toys, and skip one step at a time.

```python
def spoil(photos: torch.Tensor, how: str) -> torch.Tensor:
    """Damage photos in the way that a forgotten step would."""
    x = photos.float() / 255
    empty = (x - 0.5).abs().amax(dim=1, keepdim=True) < 0.02
    if how == "background left in":  # a wall above a floor
        room = torch.zeros_like(x) + torch.tensor([0.75, 0.7, 0.6])[:, None, None]
        room[:, :, 40:] = torch.tensor([0.35, 0.2, 0.1])[:, None, None]
        x = torch.where(empty, room, x)
    if how == "not framed":  # small, and in a corner
        small = F.interpolate(x, (32, 32), mode="bilinear", antialias=True)
        x = torch.full_like(x, 0.5)
        x[:, :, 4:36, 28:60] = small
    return (x * 255).round().byte()


steps, rows = {}, []
for how in ("all steps", "background left in", "not framed"):
    used = spoil(photos.cpu(), how).to(pipeline.device)
    grids = make(used)
    steps[how] = overlap(grids, truth).mean().item()
    print(f"{how:20} match {steps[how]:.2f}")
    rows += [(how, tiles(used[:8].cpu() / 255, 110)), ("", shade(grids[:8], 110, color=BLUE))]
show(make_sheet(rows), "steps", "The same toys with all steps, and with one step left out")
```

Expected output:

```text
all steps            match 0.54
background left in   match 0.09
not framed           match 0.11
```

![The same toys with all steps, and with one step left out](expected/images/steps.png)

Nothing crashes, and no warning appears. The shapes are wrong, and that is all you see. That is why this mistake is so common.

## Real photos

The honest test comes last. Our model has seen 2,000 toys and not a single real photo.

```python
made_real = make((framed * 255).round().byte().to(pipeline.device))
rows = [("real photos", tiles(framed)), ("made from the photo", shade(made_real, 128, color=BLUE))]
show(make_sheet(rows), "real_photos", "Real photos, and what our toy model makes of them")
runs.cleanup()
```

![Real photos, and what our toy model makes of them](expected/images/real_photos.png)

Look closely, and be honest. A lamp or a shelf may come out right, but most of the others are wrong. Our toys have straight legs, one flat color and no cushions. The model has never seen leather, wood or a shadow on the floor.

This difference between training photos and real photos is called the **domain gap**. There are four ways to make it smaller:

| Way | What it does |
|---|---|
| More variety in the training photos | Random views, light, colors and lenses. We did a little of this |
| Better training shapes | Real furniture from open collections, instead of toys |
| A ready-made image encoder | DINOv2 knows real photos already |
| The same preparation for all photos | Cut out and frame, as above |

The full-size version of this chapter uses all four. Its settings are in `configs/full.toml`. It needs a rented graphics card, and its data pack is still in preparation.

## The script

`script.py` trains milestone M3. With a finished run you can use your own photos:

```bash
uv run flow3d milestone m3
uv run flow3d sample --run output/runs/NAME --image my_chair.jpg
```

```python
import argparse
from pathlib import Path

from flow3d.core.pipeline import Pipeline
from flow3d.core.runs import RunFolder
from flow3d.core.settings import load


def main(argv: list[str] | None = None) -> dict:
    """Train a photo-to-3D model from a settings file. Returns the report."""
    parser = argparse.ArgumentParser(description="Train a model that turns photos into shapes")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.toml"))
    parser.add_argument("--runs", type=Path, default=Path("output/runs"))
    parser.add_argument("changes", nargs="*", help="such as sample.guidance=3")
    args = parser.parse_args(argv)
    folder = RunFolder.create(load(args.config, args.changes), args.runs)
    report = Pipeline(folder, model_id="m3").run()
    print(f"report and pictures: {folder.path}")
    return report
```

## Pitfalls

| Symptom | Likely cause | Fix |
|---|---|---|
| Every photo gives [a random good shape](../../gallery/README.md#photo_ignored) | The photo tokens never reach the blocks, or the photo is always hidden | Compare the match with the right and with a wrong photo |
| Shapes are [swollen or torn](../../gallery/README.md#guidance_too_strong) | The guidance is too strong | Go back to a strength of 2 |
| [Slabs and walls](../../gallery/README.md#background_as_object) instead of the object | The background was not removed | Look at the framed photo before you blame the model |
| The back is [flat or missing](../../gallery/README.md#flat_hidden_side) | With very few steps, the model returns the average of all possible backs | Take about 25 steps, and try other seeds |
| Good on renders, poor on photos | The domain gap | More variety, and a ready-made image encoder |

## Going bigger

| | This chapter | Pro size |
|---|---|---|
| Photo | 64 × 64 pixels, 64 tokens | 518 × 518 pixels and more, over 1,300 tokens |
| Image encoder | Our own, 0.4 million weights | DINOv2 with 300 million to 1 billion weights |
| Training photos | 4 for each toy | 24 to 150 for each object, with realistic light |
| Recipe | Cut out, frame, look at every step, guide | The same |

## Recap

- A photo becomes tokens, and every vector looks at them in every block.
- Hidden photos in training teach the model what "no photo" means, and guidance needs this.
- More guidance means less variety and a closer match, until the match stops growing.
- Training photos and real photos must go through the same cut-out and the same frame.
- The hidden side is always a guess, so tell people about it.

## Quiz

Answer first, then open the explanation.

**Question 1.** Without a photo, the arrow for one number is 1. With the photo, it is −1. What do you get with a guidance strength of 2?

- A. −3
- B. −2
- C. 3

<details><summary>Show the answer</summary>

- A is right. The photo adds −2. So 1 + 2 · (−2) = −3.
- B is wrong. This is only 2 · (−1). The strength multiplies the difference, not the arrow.
- C is wrong. Watch the sign: the photo pulls the arrow down, not up.

Read again: [The problem](#the-problem).

</details>

**Question 2.** Why do we hide the photo in 10% of the training steps?

- A. To save time, because these steps need no image encoder
- B. To teach the model what to do without a photo, because guidance compares both cases
- C. To make the model robust against damaged photos

<details><summary>Show the answer</summary>

- A is wrong. The saving is tiny, and it is not the reason.
- B is right. Without this, the arrow "without a photo" would be meaningless, and so would the difference.
- C is wrong. A hidden photo is not a damaged one. The model learns a separate sign for "no photo".

Read again: [The problem](#the-problem).

</details>

**Question 3.** Your model makes good shapes, and the overlap with the shape in the photo is 0.3. With a wrong photo, it is also 0.3. What do you conclude?

- A. The match is fair, and more training will help
- B. The guidance is too strong
- C. The model ignores the photo

<details><summary>Show the answer</summary>

- A is wrong. The second number shows that this overlap is only luck.
- B is wrong. Too much guidance distorts shapes, but the right photo would still win.
- C is right. If the photo made any difference, the right one would score higher.

Read again: [Look at the results](#look-at-the-results).

</details>

**Question 4.** The model works well on your renders and poorly on photos from your phone. What do you check first?

- A. Look at the phone photos after they are cut out and framed
- B. Make the flow model larger
- C. Turn up the guidance

<details><summary>Show the answer</summary>

- A is right. If the object is not alone, centered and complete, the rest cannot work. It takes one minute to check.
- B is wrong. A larger model trained on the same photos has the same gap.
- C is wrong. This forces the model to follow what it sees, even if it sees a wall.

Read again: [Only the object, please](#only-the-object-please).

</details>

**Question 5.** Why can we save the tokens of DINOv2, but not those of our tiny image encoder?

- A. The tiny encoder makes too many tokens
- B. DINOv2 stays fixed, while the tiny encoder changes in every training step
- C. The license of DINOv2 requires it

<details><summary>Show the answer</summary>

- A is wrong. Both make about the same number, 64 and 65.
- B is right. Saved tokens of a changing network would be out of date after one step.
- C is wrong. The license, Apache 2.0, says nothing about this.

Read again: [A ready-made eye](#a-ready-made-eye).

</details>

## Exercises

The tasks are in [exercises.py](exercises.py), each with a hint. Worked answers are in [solutions.py](solutions.py).

| Task | Level | What you do |
|---|---|---|
| ch11.e1 | warm-up | Turn the dial by hand |
| ch11.e2 | warm-up | Find out how many photos are hidden |
| ch11.e3 | core | Break the background removal, and find out why |
| ch11.e4 | core | Prove that a model looks at the photo |
| ch11.e5 | stretch | Guide only in the middle of the way |

## Further reading

- [3D generators](../../docs/resources.md#stage-4-full-3d-generators) lists the models that turn photos into shapes.
- [License traps](../../docs/resources.md#11-license-traps) explains which image encoders and background removers you may use.
- [Evaluation](../../docs/resources.md#10-evaluation) shows how others measure the match with a photo.
