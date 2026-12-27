# GENERATED from chapters/ch21_fine_tuning/main.py: edit the chapter, not this file.
"""Library code from chapters/ch21_fine_tuning. Its page explains every line."""

from pathlib import Path

import torch
import torch.nn as nn

from flow3d.core.fit import averaged_weights
from flow3d.core.runs import RunFolder
from flow3d.core.settings import SettingsError
from flow3d.core.stages import Generator, Latent, build, find, register
from flow3d.train.precision import checkpoint_blocks

PARTS = ("ask", "tell", "join")  # the matrices inside every attention layer


class Pair(nn.Module):
    """Two thin matrices. Together they change what one frozen layer does."""

    def __init__(self, inside: int, outside: int, rank: int):
        super().__init__()
        self.down = nn.Linear(inside, rank, bias=False)
        self.up = nn.Linear(rank, outside, bias=False)
        nn.init.zeros_(self.up.weight)  # at first, the pair changes nothing

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The extra part of the answer."""
        return self.up(self.down(x.to(self.down.weight.dtype)))


class Additions(nn.Module):
    """One pair for every chosen layer of a model. Only these are trained and saved."""

    def __init__(self, model: nn.Module, rank: int, parts: tuple[str, ...] = PARTS):
        super().__init__()
        layers = dict(model.named_modules())
        self.names = [
            name
            for name, layer in layers.items()
            if isinstance(layer, nn.Linear) and name.split(".")[-1] in parts
        ]
        self.pairs = nn.ModuleList(
            Pair(layers[n].in_features, layers[n].out_features, rank) for n in self.names
        )


class Tuned:
    """A frozen model that can use additions. It holds the hooks between both."""

    def __init__(self, model: nn.Module, names: list[str]):
        self.model, self.now, self.strength = model.requires_grad_(False), None, 1.0
        layers = dict(model.named_modules())
        for number, name in enumerate(names):
            layers[name].register_forward_hook(self._add(number))

    def _add(self, number: int):
        """The hook for one layer."""

        def hook(_layer, inputs, answer: torch.Tensor):
            """Called after each run of the layer. It adds what the pair says."""
            if self.now is None or self.strength == 0:
                return answer
            return answer + (self.strength * self.now.pairs[number](inputs[0])).to(answer.dtype)

        return hook

    def use(self, additions: Additions | None, strength: float = 1.0) -> nn.Module:
        """The model with these additions, or without any."""
        self.now, self.strength = additions, strength
        return self.model


def check_base(name: str) -> None:
    """Refuse generators with several stages: each of them would need its own additions."""
    kind = find("generator", name)
    if kind.parts is not Generator.parts or name in ("lora_flow", "few_step", "simple"):
        raise SettingsError(f"generator {name!r} cannot be fine-tuned. Use vecset_flow or similar")


def open_base(settings) -> Generator:
    """The finished generator to start from, with its weights and its scale."""
    start = settings.finetune.from_run
    if start == "reused:triposg":
        from flow3d.finetune.triposg import TripoFlow

        return TripoFlow(settings)
    run = RunFolder(Path(start))
    if not run.finished("generator"):
        raise SettingsError(f"{run.path} has no finished generator")
    base = build("generator", run.settings.generator.name, run.settings)
    base.load_state_dict(averaged_weights(run.load("generator")[0]))
    if run.checkpoint("latent_scale").exists():
        known, _ = run.load("latent_scale")
        base.scale = known["mean"], known["std"]
    return base


@register("generator", "lora_flow")
class LoraFlow(Generator):
    """A finished generator with small additions that learn something new."""

    def __init__(self, settings):
        super().__init__()
        base = open_base(settings).eval()
        if settings.speed.grad_checkpointing:
            checkpoint_blocks(base)
        base.steps, base.strength = settings.sample.steps, settings.sample.guidance
        self.additions = Additions(base, settings.finetune.rank)
        self.scale, self.strength = base.scale, settings.finetune.scale
        # The old model knows best how it wants to see photos.
        self.photos, self.photo_from_file = base.photos, base.photo_from_file
        self.frozen_bytes = sum(p.numel() * p.element_size() for p in base.parameters())
        self._tuned = Tuned(base, self.additions.names)  # not a module, so it is never saved

    def base(self, additions: Additions) -> Generator:
        """The old model on the right device, with these additions."""
        model = self._tuned.use(additions, self.strength)
        return model.to(next(additions.parameters()).device)

    def parts(self) -> list:
        """Only the additions are trained."""
        return [("generator", self.additions, self.loss_with)]

    def loss_with(self, additions: Additions, latent: Latent, seen) -> torch.Tensor:
        """The usual loss of the old model."""
        return self.base(additions).loss(latent, seen)

    def loss(self, latent: Latent, seen=None) -> torch.Tensor:
        """The same, with its own additions."""
        return self.loss_with(self.additions, latent, seen)

    def sample(self, condition, seed: int, count: int = 1) -> Latent:
        """New latents in the usual way of the old model."""
        return self.base(self.additions).sample(condition, seed, count)
