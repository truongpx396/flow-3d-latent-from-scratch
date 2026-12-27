# GENERATED from chapters/ch21_fine_tuning/main.py: edit the chapter, not this file.
"""Library code from chapters/ch21_fine_tuning. Its page explains every line."""

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from flow3d.core.device import seeded
from flow3d.core.download import reused_part
from flow3d.core.settings import SettingsError
from flow3d.core.stages import Autoencoder, Generator, GridField, Latent, register
from flow3d.data.background import cut_out, open_photo
from flow3d.flow.paths import mix, velocity_target
from flow3d.flow.sampler import euler
from flow3d.flow.time_sampling import middle_times, uniform_times
from flow3d.models.image_guidance import follow
from flow3d.models.vecset_autoencoder import SetBlock, SetDecoder, VecSetField, far_points
from flow3d.nn.attention import Attention
from flow3d.nn.image_encoder import NEW_NAMES, DinoEncoder
from flow3d.train.precompute import fingerprint, remember


def even(x: torch.Tensor) -> torch.Tensor:
    """Give every row the same length, so that no single match can become too strong."""
    return x * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6).to(x.dtype)


class EvenAttention(Attention):
    """Attention whose queries and keys all have the same length."""

    def __init__(self, width: int, heads: int, other: int | None = None):
        super().__init__(width, heads, other)
        self.ask_size = nn.Parameter(torch.ones(width // heads))
        self.tell_size = nn.Parameter(torch.ones(width // heads))

    def forward(self, x: torch.Tensor, other: torch.Tensor | None = None) -> torch.Tensor:
        """The same as in chapter 05, with one more line."""
        q = self.split(self.ask(x))
        k, v = (self.split(part) for part in self.tell(x if other is None else other).chunk(2, -1))
        q, k = even(q) * self.ask_size, even(k) * self.tell_size
        answer = F.scaled_dot_product_attention(q, k, v)
        return self.join(answer.transpose(1, 2).flatten(2))


class TripoBlock(nn.Module):
    """Look at the shape, look at the photo, think. Late blocks also see an early result."""

    def __init__(self, width: int, heads: int, other: int, late: bool):
        super().__init__()
        if late:
            self.mix, self.mix_norm = nn.Linear(2 * width, width), nn.LayerNorm(width)
        self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(width) for _ in range(3))
        self.look = EvenAttention(width, heads)
        self.look_at_photo = EvenAttention(width, heads, other)
        self.think = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )

    def forward(self, x: torch.Tensor, photo: torch.Tensor, early=None) -> torch.Tensor:
        """x: (batch, tokens, width). early: the answer of the matching early block."""
        if early is not None:
            x = self.mix_norm(self.mix(torch.cat([early, x], dim=-1)))
        x = x + self.look(self.norm1(x))
        x = x + self.look_at_photo(self.norm2(x), photo)
        return x + self.think(self.norm3(x))


def clock_waves(t: torch.Tensor, width: int) -> torch.Tensor:
    """The time as waves. TripoSG counts from 1000 (noise) down to 0 (shape)."""
    speeds = torch.exp(-math.log(10000) * torch.arange(width // 2, device=t.device) / (width // 2))
    angle = (1 - t.float())[:, None] * 1000 * speeds
    return torch.cat([angle.sin(), angle.cos()], dim=-1)


class TripoNet(nn.Module):
    """The flow network of TripoSG. The time is an extra token at the front."""

    def __init__(self, channels=64, width=2048, layers=21, heads=16, other=1024):
        super().__init__()
        self.width, self.half = width, layers // 2
        self.enter = nn.Linear(channels, width)
        self.clock = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )
        self.blocks = nn.ModuleList(
            TripoBlock(width, heads, other, late=i > self.half) for i in range(layers)
        )
        self.norm, self.leave = nn.LayerNorm(width), nn.Linear(width, channels)

    def forward(self, x: torch.Tensor, t: torch.Tensor, photo: torch.Tensor) -> torch.Tensor:
        """x: (batch, tokens, channels). t: (batch,) from 0 (noise) to 1 (shape)."""
        kind = self.enter.weight.dtype
        clock = self.clock(clock_waves(t, self.width).to(kind))
        x, photo = torch.cat([clock[:, None], self.enter(x.to(kind))], dim=1), photo.to(kind)
        kept = []
        for i, block in enumerate(self.blocks):
            x = block(x, photo, kept.pop() if i > self.half else None)
            if i < self.half:
                kept.append(x)
        return self.leave(self.norm(x))[:, 1:].float()


FLOW_NAMES = {
    "time_proj.linear_1": "clock.0",
    "time_proj.linear_2": "clock.2",
    "proj_in": "enter",
    "norm_out": "norm",
    "proj_out": "leave",
    "skip_linear": "mix",
    "skip_norm": "mix_norm",
    "attn1.norm_q.weight": "look.ask_size",
    "attn1.norm_k.weight": "look.tell_size",
    "attn2.norm_q.weight": "look_at_photo.ask_size",
    "attn2.norm_k.weight": "look_at_photo.tell_size",
    "attn1": "look",
    "attn2": "look_at_photo",
    "to_out.0": "join",
    "ff.net.0.proj": "think.0",
    "ff.net.2": "think.2",
}


def join_heads(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, heads: int, cross: bool):
    """Our two matrices `ask` and `tell` from the three matrices of TripoSG.

    TripoSG puts q, k and v in one row and deals it out to the heads. So the first head finds its
    own q, k and v next to each other. We store all q first, and then all k and all v.
    """
    if cross:
        k, v = torch.cat([k, v]).unflatten(0, (heads, -1)).chunk(2, dim=1)
        return q, torch.cat([k.flatten(0, 1), v.flatten(0, 1)])
    parts = torch.cat([q, k, v]).unflatten(0, (heads, -1)).chunk(3, dim=1)
    q, k, v = (part.flatten(0, 1) for part in parts)
    return q, torch.cat([k, v])


def rename(weights: dict, names: dict[str, str], heads) -> dict[str, torch.Tensor]:
    """Published weights with our names. heads: a function from a name to a number of heads."""

    def ours(name: str) -> str:
        """Our name for one of theirs."""
        for old, new in names.items():
            name = name.replace(old, new)
        return name

    out = {}
    for name, values in weights.items():
        start, _, end = name.rpartition(".to_")
        if end in ("k.weight", "v.weight"):
            continue  # they come together with q
        if end != "q.weight":
            out[ours(name)] = values
            continue
        k, v = weights[f"{start}.to_k.weight"], weights[f"{start}.to_v.weight"]
        ask, tell = join_heads(values, k, v, heads(name), cross="attn2" in start)
        for part, matrix in (("ask", ask), ("tell", tell)):
            out[ours(f"{start}.{part}.weight")] = matrix
            out[ours(f"{start}.{part}.bias")] = torch.zeros(len(matrix), dtype=matrix.dtype)
    return out


def read_weights(path: Path, kind: torch.dtype) -> dict[str, torch.Tensor]:
    """All tensors of a file in a smaller number format, one after the other to save memory."""
    with safe_open(str(path), framework="pt") as file:
        return {name: file.get_tensor(name).to(kind) for name in file.keys()}


def load_net(path: Path, kind: torch.dtype = torch.bfloat16, **size) -> TripoNet:
    """The flow network with its published weights, in half precision: 2.9 GB instead of 5.8."""
    with torch.device("meta"):  # no memory for weights that are replaced at once
        net = TripoNet(**size)
    heads = net.blocks[0].look.heads
    weights = rename(read_weights(path, kind), FLOW_NAMES, lambda _: heads)
    net.load_state_dict(weights, assign=True)
    return net.eval().requires_grad_(False)


UNITS = -600.0  # near the surface, its numbers are about -600 times the distance. We measured it.


def waves(points: torch.Tensor) -> torch.Tensor:
    """Positions for TripoSG: from -1 to 1, and 8 speeds without the factor pi."""
    points = points * 2
    angle = points[..., None] * 2.0 ** torch.arange(8, device=points.device)
    return torch.cat([points, angle.sin().flatten(-2), angle.cos().flatten(-2)], dim=-1)


class TripoDecoder(SetDecoder):
    """The decoder of chapter 09 with other waves."""

    def __init__(self, width: int, heads: int, channels: int, layers: int):
        super().__init__(width, heads, channels, layers)
        self.enter = nn.Linear(51, width)

    def answer(self, known: torch.Tensor, places: torch.Tensor) -> torch.Tensor:
        """Distances (batch, count) at places (batch, count, 3), one shape after the other."""
        parts = [
            self.leave(self.ask(self.enter(waves(p[None]).to(k.dtype)), k[None]))[..., 0].float()
            for k, p in zip(known, places, strict=True)
        ]
        return torch.cat(parts) / UNITS


class TripoEncoder(nn.Module):
    """The encoder of chapter 09 with more blocks."""

    def __init__(self, width: int, heads: int, channels: int, layers: int):
        super().__init__()
        self.enter = nn.Linear(54, width)
        self.blocks = nn.ModuleList(SetBlock(width, heads, cross=i == 0) for i in range(layers))
        self.leave = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * channels))

    def forward(self, points: torch.Tensor, normals: torch.Tensor, chosen: torch.Tensor):
        """Middle and spread of one vector for each chosen point. chosen: (batch, count)."""
        x = torch.cat([waves(points), normals], dim=-1).to(self.enter.weight.dtype)
        known = self.enter(x)
        x = known.gather(1, chosen[..., None].expand(-1, -1, known.shape[-1]))
        for i, block in enumerate(self.blocks):
            x = block(x, known) if i == 0 else block(x)
        middle, spread = self.leave(x).float().chunk(2, dim=-1)
        return torch.cat([middle, (spread / 2).exp()], dim=-1)


SHAPE_NAMES = {
    "encoder.proj_in": "encoder.enter",
    "encoder.norm_out": "encoder.leave.0",
    "post_quant": "decoder.unpack",
    "quant": "encoder.leave.1",
    "decoder.proj_query": "decoder.enter",
    "decoder.norm_out": "decoder.leave.0",
    "decoder.proj_out": "decoder.leave.1",
    "norm3": "norm.think",
    "norm2": "norm.look",
    "attn2.norm_cross": "norm.other",
    "norm1": "norm.look",
    "norm.look": "norm1",
    "norm.think": "norm2",
    "norm.other": "norm3",
    "attn1": "look",
    "attn2": "look",
    "to_out.0": "join",
    "ff.net.0.proj": "think.0",
    "ff.net.2": "think.2",
}


def load_shape_coder(path: Path, size=(512, 8, 1024, 8, 16, 64)) -> nn.ModuleDict:
    """Encoder and decoder of TripoSG with their published weights."""
    wide, blocks, wide2, heads, blocks2, channels = size
    with torch.device("meta"):
        coder = nn.ModuleDict({
            "encoder": TripoEncoder(wide, heads, channels, blocks + 1),
            "decoder": TripoDecoder(wide2, heads, channels, blocks2),
        })  # fmt: skip
    names = {f"decoder.blocks.{blocks2}.": "decoder.ask."} | SHAPE_NAMES
    weights = rename(read_weights(path, torch.float32), names, lambda _: heads)
    coder.load_state_dict(weights, assign=True)
    return coder.eval().requires_grad_(False)


class TripoEye(DinoEncoder):
    """DINOv2-large, which is what TripoSG sees of a photo: 257 tokens with 1024 numbers."""

    def __init__(self, width: int = 1024, layers: int = 24, heads: int = 16):
        super().__init__(width, layers, heads)
        self.registers = nn.Parameter(torch.zeros(1, 0, width))  # this version has none

    def forward(self, photo: torch.Tensor) -> torch.Tensor:
        """Photos (batch, 3, 224, 224) as bytes. All 16 x 16 parts are kept."""
        mean = torch.tensor([0.485, 0.456, 0.406], device=photo.device)[:, None, None]
        spread = torch.tensor([0.229, 0.224, 0.225], device=photo.device)[:, None, None]
        x = self.patches((photo.float() / 255 - mean) / spread)
        grid = self.place[:, 1:].transpose(1, 2).unflatten(2, (37, 37))
        x = x + F.interpolate(grid, x.shape[-2:], mode="bicubic")
        whole = (self.whole + self.place[:, :1]).expand(len(x), -1, -1)
        tokens = torch.cat([whole, x.flatten(2).transpose(1, 2)], dim=1)
        for layer in self.layers:
            tokens = layer(tokens)
        return self.norm(tokens)


def load_eye(path: Path, **size) -> TripoEye:
    """The photo encoder with its published weights."""
    weights = {}
    for name, values in read_weights(path, torch.float32).items():
        for theirs, ours in NEW_NAMES.items():
            name = name.replace(theirs, ours)
        weights[name] = values
    weights.pop("embeddings.mask_token", None)
    model = TripoEye(**size)
    model.load_state_dict(weights | {"registers": model.registers})
    return model.eval().requires_grad_(False)


def white_frame(picture: torch.Tensor, size: int = 224) -> torch.Tensor:
    """A cut-out (h, w, 4) in the middle of a white square, as TripoSG has learned it."""
    rows, columns = torch.where(picture[..., 3] > 0.5)
    if len(rows) == 0:
        raise ValueError("the mask is empty: no object was found in this photo")
    part = picture[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1]
    high, wide = part.shape[:2]
    side = round(max(high, wide) * 1.05)
    square = torch.ones(side, side, 3)
    top, left, mask = (side - high) // 2, (side - wide) // 2, part[..., 3:]
    square[top : top + high, left : left + wide] = part[..., :3] * mask + 1 - mask
    x = F.interpolate(square.permute(2, 0, 1)[None], (size, size), mode="bilinear", antialias=True)
    return (x[0].clamp(0, 1) * 255).round().byte()


@torch.no_grad()
def eye_tokens(photos: torch.Tensor, device) -> torch.Tensor:
    """What TripoSG sees of photos (count, 3, 224, 224): (count, 257, 1024), kept in a file."""
    eye = load_eye(reused_part("large_image_encoder")).to(device)
    key = fingerprint(eye.patches, photos)  # a small part is enough to know the encoder

    def look() -> dict:
        """A few photos at once."""
        return {"tokens": torch.cat([eye(p.to(device)).half().cpu() for p in photos.split(16)])}

    return remember(Path(f"output/features/triposg-{key}.safetensors"), key, look)["tokens"]


@register("autoencoder", "triposg")
class TripoAutoencoder(Autoencoder):
    """The finished autoencoder of TripoSG. It is not trained here."""

    trainable = False
    normalize_latents = False  # the generator has learned with these numbers as they are

    def __init__(self, settings):
        super().__init__()
        a = settings.autoencoder
        if a.latent_channels != 64:
            raise SettingsError("autoencoder 'triposg' needs latent_channels = 64")
        self.count, self.points, self.grid_size = a.latent_tokens, a.points, settings.data.grid
        self.coder = load_shape_coder(reused_part("shape_coder"))

    def encode(self, shape: GridField) -> Latent:
        """Surface points to the middle and the spread of each vector, a few shapes at once."""
        if "surface_points" not in shape.extra:
            raise SettingsError("TripoSG needs surface points: use a data pack")
        x, out = shape.extra, []
        for points, normals in zip(
            x["surface_points"].split(4), x["surface_normals"].split(4), strict=True
        ):
            points, normals = points[:, : self.points], normals[:, : self.points]
            chosen = far_points(points[:, : 4 * self.count], self.count)
            out.append(self.coder["encoder"](points, normals, chosen))
        return Latent(torch.cat(out))

    def decode(self, latent: Latent) -> VecSetField:
        """Shapes that can be read anywhere."""
        decoder = self.coder["decoder"]
        middle = latent.raw()[..., :64]  # encoded shapes also have a spread behind it
        known = decoder.talk(middle.to(decoder.unpack.weight.dtype))
        return VecSetField(decoder.answer, known, self.grid_size)


class SeesPhotos(Generator):
    """The part of the generator that prepares photos."""

    def photos(self, source, shapes, split: str, settings, device) -> torch.Tensor:
        """Tokens of the photos in a data pack: (shapes, photos of each, 257, 1024)."""
        if "views" not in shapes.extra:
            raise SettingsError("TripoSG needs photos. Make a pack with: flow3d data --views 8")
        views = shapes.extra["views"][:, : 4 if split == "train" else 2]
        framed = torch.stack([white_frame(v.float() / 255) for v in views.flatten(0, 1)])
        return eye_tokens(framed, device).unflatten(0, views.shape[:2]).to(device)

    def photo_from_file(self, path: Path, settings, device) -> torch.Tensor:
        """Tokens of one photo of your own, without its background."""
        return eye_tokens(white_frame(cut_out(open_photo(path)))[None], device).to(device)


class TripoFlow(SeesPhotos):
    """The finished generator of TripoSG, ready for additions."""

    def __init__(self, settings, net: TripoNet | None = None):
        super().__init__()
        a, g = settings.autoencoder, settings.generator
        self.count, self.channels, self.steps = a.latent_tokens, 64, settings.sample.steps
        self.strength, self.drop_rate = settings.sample.guidance, settings.condition.drop_rate
        self.times = middle_times if g.time_sampling == "middle" else uniform_times
        self.net = net or load_net(reused_part("shape_flow"))

    def loss(self, latent: Latent, condition: torch.Tensor | None = None) -> torch.Tensor:
        """How wrong the arrows are. A share of the photos is replaced by zeros."""
        middle, spread = latent.tokens.chunk(2, dim=-1)
        data = middle + spread * torch.randn_like(middle)  # new every time, as in its training
        hide = torch.rand(len(data), device=data.device) < self.drop_rate
        seen = condition.float() * ~hide[:, None, None]
        noise, t = torch.randn_like(data), self.times(len(data), data.device)
        guess = self.net(mix(noise, data, t), t, seen)
        return F.mse_loss(guess, velocity_target(noise, data))

    def sample(self, condition: torch.Tensor | None, seed: int, count: int = 1) -> Latent:
        """New shapes for one photo, or for one photo each."""
        if condition is None:
            raise SettingsError("TripoSG needs a photo")
        device = next(self.parameters()).device
        noise = torch.randn(count, self.count, self.channels, generator=seeded(seed, 3)).to(device)
        photo = condition.to(device).float().expand(count, -1, -1)

        def arrow(x: torch.Tensor, t: torch.Tensor, _=None) -> torch.Tensor:
            """With and without the photo, one after the other to save memory."""
            with_photo = self.net(x, t, photo)
            return follow(self.net(x, t, torch.zeros_like(photo)), with_photo, self.strength)

        return Latent(euler(arrow, noise, self.steps))
