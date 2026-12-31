# GENERATED from chapters/ch11_image_to_3d/main.py: edit the chapter, not this file.
"""Library code from chapters/ch11_image_to_3d. Its page explains every line."""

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
