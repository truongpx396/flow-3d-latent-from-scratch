"""Image features for the trial: DINOv2-small with registers, written out in plain PyTorch.

Reused part (research R9). Weights: facebook/dinov2-with-registers-small, Apache-2.0.
The file is about 88 MB. It is fetched once, at a fixed version, and its fingerprint is checked.
"""

import hashlib
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from dev.trials.data import fetch

SOURCE = "https://huggingface.co/facebook/dinov2-with-registers-small/resolve/"
REVISION = "0d9846e56b43a21fa46d7f3f5070f0506a5795a9"
SHA256 = "78e7f952c5af83cf6da38f08ff52b062bbe00c1adf39c4c7e0361969f27abae7"
WIDTH, LAYERS, HEADS, PATCH = 384, 12, 6, 14
MEAN, SPREAD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # colors as in its training
GREY = 0.5  # background behind the object


class Layer(nn.Module):
    """One transformer block of DINOv2."""

    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(WIDTH, eps=1e-6), nn.LayerNorm(WIDTH, eps=1e-6)
        self.query, self.key, self.value = (nn.Linear(WIDTH, WIDTH) for _ in range(3))
        self.join = nn.Linear(WIDTH, WIDTH)
        self.fc1, self.fc2 = nn.Linear(WIDTH, 4 * WIDTH), nn.Linear(4 * WIDTH, WIDTH)
        self.scale1, self.scale2 = (nn.Parameter(torch.ones(WIDTH)) for _ in range(2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, tokens, width)."""
        y = self.norm1(x)
        q, k, v = (
            part(y).unflatten(-1, (HEADS, -1)).transpose(1, 2)
            for part in (self.query, self.key, self.value)
        )
        seen = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)
        x = x + self.scale1 * self.join(seen)
        return x + self.scale2 * self.fc2(F.gelu(self.fc1(self.norm2(x))))


class ImageEncoder(nn.Module):
    """Pictures (batch, 3, 224, 224) in 0..1 to 261 tokens (batch, 261, 384).

    The tokens are one for the whole picture, four registers, and 16 x 16 patches.
    """

    def __init__(self):
        super().__init__()
        self.patches = nn.Conv2d(3, WIDTH, PATCH, stride=PATCH)
        self.whole = nn.Parameter(torch.zeros(1, 1, WIDTH))
        self.registers = nn.Parameter(torch.zeros(1, 4, WIDTH))
        self.place = nn.Parameter(torch.zeros(1, 37 * 37 + 1, WIDTH))
        self.layers = nn.ModuleList(Layer() for _ in range(LAYERS))
        self.norm = nn.LayerNorm(WIDTH, eps=1e-6)

    def forward(self, pictures: torch.Tensor) -> torch.Tensor:
        """Features of a batch of pictures."""
        mean, spread = (torch.tensor(v, device=pictures.device) for v in (MEAN, SPREAD))
        x = self.patches((pictures - mean[:, None, None]) / spread[:, None, None])
        side = x.shape[-1]
        grid = self.place[:, 1:].transpose(1, 2).unflatten(2, (37, 37))
        place = F.interpolate(grid, (side, side), mode="bicubic", antialias=True)
        x = (x + place).flatten(2).transpose(1, 2)
        whole = self.whole + self.place[:, :1]
        x = torch.cat([whole.expand(len(x), -1, -1), self.registers.expand(len(x), -1, -1), x], 1)
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


def rename(name: str) -> str:
    """Names in the published file to our names."""
    for theirs, ours in (
        ("embeddings.patch_embeddings.projection", "patches"),
        ("embeddings.cls_token", "whole"),
        ("embeddings.register_tokens", "registers"),
        ("embeddings.position_embeddings", "place"),
        ("encoder.layer.", "layers."),
        ("attention.attention.", ""),
        ("attention.output.dense", "join"),
        ("layer_scale1.lambda1", "scale1"),
        ("layer_scale2.lambda1", "scale2"),
        ("mlp.", ""),
        ("layernorm.", "norm."),
    ):
        name = name.replace(theirs, ours)
    return name


def load_encoder(folder: Path, device: torch.device) -> ImageEncoder:
    """The encoder with its published weights."""
    path = folder / "dinov2-small.safetensors"
    if not path.exists():
        print("fetching DINOv2-small with registers (88 MB, Apache-2.0)")
        data = fetch(f"{SOURCE}{REVISION}/model.safetensors")
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise SystemExit("the downloaded weights do not match their fingerprint")
        folder.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        partial.write_bytes(data)
        os.replace(partial, path)
    weights = {rename(k): v for k, v in load_file(str(path)).items()}
    weights.pop("embeddings.mask_token")  # only for its own training
    model = ImageEncoder()
    model.load_state_dict(weights)
    return model.eval().requires_grad_(False).to(device)


def on_grey(views: torch.Tensor) -> torch.Tensor:
    """Byte pictures with a mask (batch, h, w, 4) to pictures (batch, 3, h, w) on grey."""
    x = views.float() / 255
    return (x[..., :3] * x[..., 3:] + GREY * (1 - x[..., 3:])).permute(0, 3, 1, 2)
