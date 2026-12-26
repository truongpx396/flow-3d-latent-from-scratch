# GENERATED from chapters/ch22_serving/main.py: edit the chapter, not this file.
"""Library code from chapters/ch22_serving. Its page explains every line."""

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
