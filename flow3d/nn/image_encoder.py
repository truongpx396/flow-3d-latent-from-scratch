# GENERATED from chapters/ch11_image_to_3d/main.py: edit the chapter, not this file.
"""Library code from chapters/ch11_image_to_3d. Its page explains every line."""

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


class Features(nn.Module):
    """Stands in for an image encoder when its tokens were saved beforehand."""

    def __init__(self, count: int = 65, width: int = 384):
        super().__init__()
        self.count, self.width, self.norm = count, width, nn.LayerNorm(width)

    def forward(self, saved: torch.Tensor) -> torch.Tensor:
        """Bring saved tokens (batch, count, width) to an even scale."""
        return self.norm(saved.float())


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
