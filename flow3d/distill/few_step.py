# GENERATED from chapters/ch19_few_steps/main.py: edit the chapter, not this file.
"""Library code from chapters/ch19_few_steps. Its page explains every line."""

import math
import time
from dataclasses import replace
from functools import partial
from pathlib import Path

import torch

from flow3d.core.device import seeded
from flow3d.core.fit import averaged_weights
from flow3d.core.runs import RunFolder
from flow3d.core.settings import Settings, SettingsError
from flow3d.core.stages import Generator, Latent, build, find, register
from flow3d.distill.landmarks import jump_loss, walk_with_landmarks
from flow3d.flow.sampler import euler
from flow3d.models.image_guidance import follow
from flow3d.train.precompute import fingerprint, remember


def look(model, photo: torch.Tensor | None, count: int) -> torch.Tensor | None:
    """What the network sees of the photos: tokens for each shape. None without photos."""
    if not hasattr(model, "eye"):
        return None
    seen = model.nothing if photo is None else model.eye(photo)
    return seen.expand(count, -1, -1)


def teacher_arrow(model, photo: torch.Tensor | None, count: int):
    """The arrow that the teacher follows when it makes a shape, as a function of (x, t)."""
    seen, nothing = look(model, photo, count), look(model, None, count)
    if photo is None or seen is None:
        return lambda x, t: model.velocity(x, t, seen)

    def arrow(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Ask twice, with and without the photo."""
        return follow(model.velocity(x, t, nothing), model.velocity(x, t, seen), model.strength)

    return arrow


def check_kind(name: str) -> None:
    """Refuse generators that do not walk along one path from noise to data."""
    if not hasattr(find("generator", name), "velocity"):
        raise SettingsError(
            f"few_step cannot copy the generator {name!r}. It works with dense_flow, vecset_flow "
            "and photo_flow. A staged generator needs one student for each stage."
        )


def same_model(settings: Settings) -> Generator:
    """A generator of the teacher's kind and size, without its weights."""
    name = settings.distill.generator
    check_kind(name)
    plain = replace(settings.generator, name=name, grow_from=0)
    return build("generator", name, replace(settings, generator=plain))


def open_teacher(settings: Settings, device) -> Generator:
    """The trained generator of the run `distill.from_run`."""
    run = RunFolder(Path(settings.distill.from_run))
    if not run.finished("generator"):
        raise SettingsError(f"{run.path} has no finished generator")
    theirs, ours = run.settings, settings
    same = {
        "generator": replace(theirs.generator, grow_from=0)
        == replace(ours.generator, name=ours.distill.generator, grow_from=0),
        "autoencoder": replace(theirs.autoencoder, from_run="")
        == replace(ours.autoencoder, from_run=""),
        "data": theirs.data == ours.data,
        "condition": theirs.condition == ours.condition,
    }
    for section, fits in same.items():
        if not fits:
            raise SettingsError(f"[{section}] must be the same as in {run.path / 'settings.toml'}")
    teacher = same_model(settings).to(device)
    teacher.load_state_dict(averaged_weights(run.load("generator")[0]))
    return teacher.eval()


def teacher_paths(teacher, settings: Settings, photos: torch.Tensor | None) -> dict:
    """Landmarks of many walks, and the photo of each: a row number and a view number."""
    d, a = settings.distill, settings.autoencoder
    device = next(teacher.parameters()).device
    row, view = (torch.zeros(d.paths, dtype=torch.long) for _ in range(2))
    if photos is not None:  # every photo gets its turn
        row = torch.arange(d.paths) % len(photos)
        view = torch.arange(d.paths) // len(photos) % photos.shape[1]
    parts = []
    for number, some in enumerate(torch.arange(d.paths).split(settings.train.batch_size)):
        random = seeded(settings.run.seed, number, 19)
        noise = torch.randn(len(some), a.latent_tokens, a.latent_channels, generator=random)
        photo = None if photos is None else photos[row[some], view[some]]
        with torch.no_grad():
            arrow = teacher_arrow(teacher, photo, len(some))
        jumps = settings.sample.steps
        walked = walk_with_landmarks(arrow, noise.to(device), d.teacher_steps, jumps)
        parts.append(walked.half().cpu())  # 16 bits for each number: half the memory
    return {"landmarks": torch.cat(parts), "row": row, "view": view}


class Lessons:
    """The teacher's paths, and the photo that belongs to each."""

    def __init__(self, paths: dict, photos: torch.Tensor | None):
        self.paths, self.photos = paths, photos

    def batch(self, count: int, device) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Landmarks of random paths, and what the teacher saw."""
        pick = torch.randint(len(self.paths["row"]), (count,))
        landmarks = self.paths["landmarks"][pick].to(device).float()
        if self.photos is None:
            return landmarks, None
        return landmarks, self.photos[self.paths["row"][pick], self.paths["view"][pick]]


@torch.no_grad()
def walking_time(model, settings: Settings, some: torch.Tensor, photo) -> float:
    """Seconds that the teacher needs for all paths, from the time of one step."""
    arrow, start = teacher_arrow(model, photo, len(some)), torch.zeros(len(some)).to(some)
    arrow(some, start)  # the first call is always slower
    begin = time.perf_counter()
    arrow(some, start).sum().item()  # reading the result makes sure that the work is done
    batches = math.ceil(settings.distill.paths / len(some))
    return (time.perf_counter() - begin) * settings.distill.teacher_steps * batches


def batch_loss(
    student, jumps: int, lessons: Lessons | None, latent: Latent, photo: torch.Tensor | None
) -> torch.Tensor:
    """The loss for one batch. Without lessons, a stand-in that takes as long."""
    landmarks = latent.tokens[:, None].expand(-1, jumps + 1, -1, -1)
    if lessons is not None:
        landmarks, photo = lessons.batch(len(latent), latent.tokens.device)
    seen = look(student, photo, len(landmarks))
    return jump_loss(lambda x, t: student.velocity(x, t, seen), landmarks)


@register("generator", "few_step")
class FewStep(Generator):
    """A copy of a finished generator that makes a shape in a few jumps."""

    def __init__(self, settings: Settings):
        super().__init__()
        self.settings, self.jumps = settings, settings.sample.steps
        self.student, self.lessons = same_model(settings), None

    def parts(self) -> list:
        """Only the student learns."""
        return [("generator", self.student, lambda student, latent, photo: batch_loss(
            student, self.jumps, self.lessons, latent, photo))]  # fmt: skip

    def prepare(self, latent: Latent, photos: torch.Tensor | None, folder: Path) -> None:
        """Copy the teacher's weights into the student, and collect the teacher's paths."""
        teacher = open_teacher(self.settings, latent.tokens.device)
        self.student.load_state_dict(teacher.state_dict())
        make = partial(teacher_paths, teacher, self.settings, photos)
        path = folder / "teacher-paths.safetensors"  # a resumed run finds them here
        self.lessons = Lessons(remember(path, fingerprint(teacher), make), photos)

    def loss(self, latent: Latent, condition: torch.Tensor | None = None) -> torch.Tensor:
        """The loss for one batch."""
        return batch_loss(self.student, self.jumps, self.lessons, latent, condition)

    def sample(self, condition: torch.Tensor | None, seed: int, count: int = 1) -> Latent:
        """New latents in a few jumps, from the same noise as the teacher for the same seed."""
        a, device = self.settings.autoencoder, next(self.parameters()).device
        noise = torch.randn(count, a.latent_tokens, a.latent_channels, generator=seeded(seed, 3))
        seen = look(self.student, None if condition is None else condition.to(device), count)
        return Latent(euler(self.student.velocity, noise.to(device), self.jumps, seen))

    def preparation_seconds(self, some: Latent, photo: torch.Tensor | None) -> float:
        """For the estimate before the start."""
        return walking_time(self.student, self.settings, some.tokens, photo)
