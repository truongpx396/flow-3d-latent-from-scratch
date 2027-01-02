<!-- GENERATED from main.py: edit main.py, not this file -->
# Fewer Steps

*Last verified: 2026-12-26.* *This chapter is a draft: it works, but no outside reader has tested it yet.*

[Run this lesson in Google Colab](https://colab.research.google.com/github/truongpx396/flow-3d-latent-from-scratch/blob/main/chapters/ch19_few_steps/main.ipynb), or on your own computer.

**In one sentence:** We teach a copy of our generator to take a few long jumps instead of many short steps, and measure exactly what this speed costs.

**Everyday analogy:** The first time, you follow a walking route street by street. After a week, you know three landmarks and walk straight from one to the next. You arrive at the same place, and you look at the map much less often.

## What you will build

A new generator called `few_step`. It copies any finished model of chapters 07, 10 and 11, and then needs 4 looks at the network instead of 25 or more. The command `flow3d train distill` does all of it.

![A slow teacher marks points on its path, and a fast student learns to jump between them](images/overview.svg)

## At a glance

After this chapter you can:

- Explain why a flow model fails when its steps are too long
- Teach a student to reach the same place in a few jumps
- Bake the guidance into a model, and say what you lose
- Always report speed and quality together

| | |
|---|---|
| Read first | chapter 04, chapter 07, chapter 11, chapter 18 |
| Reading time | about 35 minutes |
| Computing time | about 3 minutes on a laptop without a GPU |
| In Google Colab | not measured yet |
| With the exercises | about 3 hours, or 6 hours with the full-size work on a graphics card (estimate) |
| Memory and disk | 3 GB and 0.2 GB |
| Cost | nothing, it runs on your own computer |
| Tracks | Laptop (required), Single-GPU (required), Scale-up (required), Practitioner (optional) |

## Where the time goes

Making one shape has two parts. The generator walks from noise to a latent. Then the decoder turns the latent into a shape. The decoder runs once, but the generator looks at its network again and again:

| Model | Steps | Looks per step | Looks for one shape |
|---|---|---|---|
| Chapter 07, no photo | 25 | 1 | 25 |
| Chapter 11, with a photo | 25 | 2, with and without the photo | 50 |
| Full size, with a photo | 50 | 2 | 100 |

So the walk is the place to save time. Why not take fewer steps?

### Why long steps miss the goal

In chapter 04, you saw that the paths of a trained model are bent. At the start, the model only sees noise. Its best guess is an average of many shapes. Along the way it becomes certain, and the arrows turn. If you follow the first arrow for too long, you miss the turn.

Think of a student who does not need the arrow at the start of a jump, but the *average* arrow of the whole jump. Following this one leads exactly to the next landmark, however bent the path is. The teacher can tell us this arrow, because it has walked the path.

Training a fast model with the help of a slow one is called **distillation**. The slow model is the *teacher*, and the fast one is the *student*.

### Work it out on paper

One number starts at 0. The teacher takes 4 steps of length 1/4. Its arrows are 4, 2, 1 and 1.

1. The teacher walks: 0, then 0 + 4/4 = 1, then 1 + 2/4 = 1.5, then 1.75, and at the end 2.
2. Now a student with 2 jumps of length 1/2. Its landmarks are the points 0, 1.5 and 2.
3. The first jump goes from 0 to 1.5. The arrow must be 1.5 / (1/2) = 3. The second goes from 1.5 to 2, so its arrow is 0.5 / (1/2) = 1.
4. Check: 0 + 3/2 = 1.5, and 1.5 + 1/2 = 2. The student arrives where the teacher does.

What if the *teacher* takes only 2 steps? It uses its own arrows at the times 0 and 1/2, which are 4 and 1. It lands at 0 + 4/2 + 1/2 = 2.5. That is 0.5 too far.

Now the same in code. First the walk that remembers its landmarks:

```python
import torch
import torch.nn.functional as F


@torch.no_grad()
def walk_with_landmarks(arrow, noise: torch.Tensor, steps: int, jumps: int) -> torch.Tensor:
    """Walk like `euler`, and keep `jumps` + 1 points of the path: (batch, jumps + 1, ...).

    arrow(x, t) gives the direction. `steps` must be a multiple of `jumps`.
    """
    if steps % jumps:
        raise ValueError(f"{steps} steps cannot be divided into {jumps} equal jumps")
    x, landmarks = noise, [noise]
    for i in range(steps):
        x = x + arrow(x, torch.full((len(x),), i / steps, device=x.device)) / steps
        if (i + 1) % (steps // jumps) == 0:
            landmarks.append(x)
    return torch.stack(landmarks, dim=1)
```

The loss picks one jump of each path at random. It compares the arrow of the student with the average arrow of this jump:

```python
def jump_loss(arrow, landmarks: torch.Tensor) -> torch.Tensor:
    """How wrong the student's arrow is for one random jump of each path."""
    count, jumps = len(landmarks), landmarks.shape[1] - 1
    row = torch.arange(count, device=landmarks.device)
    k = torch.randint(0, jumps, (count,), device=landmarks.device)
    here, there = landmarks[row, k], landmarks[row, k + 1]
    return F.mse_loss(arrow(here, k / jumps), (there - here) * jumps)
```

Check the numbers from the paper:

```python
from flow3d.distill.landmarks import jump_loss, walk_with_landmarks

ARROWS = torch.tensor([4.0, 2.0, 1.0, 1.0])


def paper_teacher(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """The arrow depends only on the time."""
    return ARROWS[(t * 4).long()][:, None]


path = walk_with_landmarks(paper_teacher, torch.zeros(1, 1), steps=4, jumps=2)[0, :, 0]
print("landmarks:       ", path.tolist())
print("student's arrows:", ((path[1:] - path[:-1]) * 2).tolist())
hasty = walk_with_landmarks(paper_teacher, torch.zeros(1, 1), steps=2, jumps=1)[0, -1, 0]
print("teacher in 2 steps:", hasty.item())
```

Expected output:

```text
landmarks:        [0.0, 1.5, 2.0]
student's arrows: [3.0, 1.0]
teacher in 2 steps: 2.5
```

## Try it with dots

In two dimensions, we can see everything. We use the chair made of dots from chapter 04, and a small network that guesses arrows.

```python
import torch.nn as nn

CHAIR = torch.tensor(  # rectangles: left, right, bottom, top
    [[-1, -0.7, 0, 1.6], [-1, 1, -0.3, 0], [-1, -0.7, -1.5, -0.3], [0.7, 1, -1.5, -0.3]]
)


def chair_dots(count: int) -> torch.Tensor:
    """Random dots inside a chair, (count, 2)."""
    low, size = CHAIR[:, [0, 2]], CHAIR[:, [1, 3]] - CHAIR[:, [0, 2]]
    which = torch.multinomial(size.prod(dim=1), count, replacement=True)
    return low[which] + torch.rand(count, 2) * size[which]


def on_chair(dots: torch.Tensor, slack: float = 0.1) -> float:
    """The share of dots inside the chair, or at most `slack` outside it."""
    x, y = dots[:, None, 0], dots[:, None, 1]
    left, right, low, high = CHAIR.T
    hit = (x > left - slack) & (x < right + slack) & (y > low - slack) & (y < high + slack)
    return hit.any(dim=1).float().mean().item()


class DotNet(nn.Module):
    """Guesses an arrow for each dot from its place and the time."""

    def __init__(self, width: int = 192):
        super().__init__()
        self.speeds = 2.0 ** torch.arange(6)
        sizes = [2 + 12, width, width, width]
        inner = [part for a, b in zip(sizes[:-1], sizes[1:], strict=True)
                 for part in (nn.Linear(a, b), nn.SiLU())]  # fmt: skip
        self.layers = nn.Sequential(*inner, nn.Linear(width, 2))

    def forward(self, x, t, condition=None):
        """x: (batch, 2), t: (batch,). Returns arrows: (batch, 2)."""
        waves = t[:, None] * self.speeds
        return self.layers(torch.cat([x, waves.sin(), waves.cos()], dim=-1))
```

The teacher learns with the usual loss of chapter 04. The student starts as a *copy* of the teacher, and learns from its paths. Both use the same training loop.

```python
import copy

from flow3d.core.device import set_seed
from flow3d.flow.paths import flow_loss


def train_dots(model: nn.Module, loss, steps: int, lr: float) -> nn.Module:
    """Plain training. loss(model) draws its own batch."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    fade = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=lr / 20)
    for _ in range(steps):
        optimizer.zero_grad()
        loss(model).backward()
        optimizer.step()
        fade.step()
    return model


def teach(teacher: nn.Module, jumps: int, steps: int = 1500) -> nn.Module:
    """A student that needs only `jumps` looks at the network."""
    paths = walk_with_landmarks(teacher, torch.randn(20_000, 2), steps=48, jumps=jumps)

    def loss(model) -> torch.Tensor:
        """512 random paths of the teacher."""
        return jump_loss(model, paths[torch.randint(len(paths), (512,))])

    return train_dots(copy.deepcopy(teacher), loss, steps, 1e-3)


set_seed(0)
dot_teacher = train_dots(DotNet(), lambda m: flow_loss(m, chair_dots(1024)), 3000, 2e-3)
dot_students = {jumps: teach(dot_teacher, jumps) for jumps in (1, 2, 4)}
```

Now the test. Teacher and student start from the same new noise, and get the same number of looks. We count two things: how many dots land on the chair, and how far each dot is from the place where the slow teacher puts it.

```python
from flow3d.core.plots import point_plot
from flow3d.core.show import show

start = torch.randn(4000, 2)
goal = walk_with_landmarks(dot_teacher, start, 48, 1)[:, -1]
panels, dot_scores = [("teacher, 48 steps", goal)], {}
print(f"teacher, 48 steps: {on_chair(goal):.0%} on the chair\n")
print(f"{'':10}{'teacher':^22}{'student':^22}")
print(f"{'':10}{'on chair':>10}{'way off':>10}{'on chair':>12}{'way off':>10}")
for jumps, student in dot_students.items():
    ends = [walk_with_landmarks(m, start, jumps, 1)[:, -1] for m in (dot_teacher, student)]
    off = [(end - goal).norm(dim=1).mean().item() for end in ends]
    dot_scores[jumps] = [on_chair(ends[0]), off[0], on_chair(ends[1]), off[1]]
    a, b, c, d = dot_scores[jumps]
    print(f"{jumps} look{'s' if jumps > 1 else ' '}   {a:10.0%}{b:10.2f}{c:12.0%}{d:10.2f}")
    if jumps < 4:
        words = "1 step" if jumps == 1 else f"{jumps} steps"
        panels += [(f"teacher, {words}", ends[0]), (f"student, {words}", ends[1])]
show(point_plot(panels, size=200, dot=1.0), "dots",
     "Where the dots land with one look and with two looks")  # fmt: skip
```

Expected output:

```text
teacher, 48 steps: 97% on the chair

                 teacher               student        
            on chair   way off    on chair   way off
1 look          100%      0.92         95%      0.02
2 looks          63%      0.47         96%      0.02
4 looks          91%      0.23         97%      0.01
```

![Where the dots land with one look and with two looks](expected/images/dots.png)

Look at the first row. The teacher with one look gets 100%, and that is a trap! The picture shows why: all its dots land on one small spot of the seat. It is the average of the whole chair. The score only asks whether a dot is on the chair, so it is happy. The column "way off" is not fooled. Chapter 18 warned us: never trust a single score.

The student needs the same single look, and it draws a real chair. Its dots land almost exactly where the slow teacher puts them.

It is not perfect. Look at the empty space under the seat. Dots that start side by side must sometimes go to different legs. One long jump cannot separate them sharply, so a few dots land between the legs. This is the price of speed.

## A student for real generators

Now we build a new stage for our pipeline. It contains the student, and knows how to get its lessons from a teacher.

Photo-guided models have a second trick to save time. In chapter 11, every step asks the network twice, with and without the photo. The difference makes the shape follow the photo more strictly. Our student never sees this. The teacher walks with guidance, and the student only learns where the walk leads. So the guidance is *baked in*, and one look per jump is enough. This alone makes it twice as fast. But the strength is now fixed: you cannot change it later.

First two helpers. One prepares what the network sees of a photo. The other builds the teacher's arrow, with guidance if there is a photo.

```python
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
```

Teacher and student must have the same form, because the student starts with the teacher's weights. So both are built by the same function. The other function opens a finished run and checks that it fits:

```python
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
```

Next, the paths. For each starting noise, the teacher walks once from noise to data, and we save its landmarks. We do this before the training, and only once. During the training, the teacher is not needed at all.

For a photo-guided model, every path belongs to one training photo. We remember which one.

```python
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
```

Two more pieces. `Lessons` hands out random paths together with their photos. `walking_time` measures one step of the teacher, so that the project can tell you *before* the start how long all paths will take.

```python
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
```

One batch of the training: pick a few saved walks, and ask the student for the average arrows of its jumps.

```python
def batch_loss(
    student, jumps: int, lessons: Lessons | None, latent: Latent, photo: torch.Tensor | None
) -> torch.Tensor:
    """The loss for one batch. Without lessons, a stand-in that takes as long."""
    landmarks = latent.tokens[:, None].expand(-1, jumps + 1, -1, -1)
    if lessons is not None:
        landmarks, photo = lessons.batch(len(latent), latent.tokens.device)
    seen = look(student, photo, len(landmarks))
    return jump_loss(lambda x, t: student.velocity(x, t, seen), landmarks)
```

At last the stage itself. The pipeline calls `prepare` once before the training. We added this small hook to all generators, and for the others it does nothing.

The method `sample` is as short as in chapter 07. Only the number of steps is much smaller.

```python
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
```

## A fast copy of your first generator

We take the model of chapter 07 and train it as usual. This is the teacher. Then we ask for a student with 4 jumps. The function `distill_settings` belongs to the command `flow3d train distill`. It copies the settings of the teacher and changes a few of them.

```python
import tempfile
import time

from flow3d.cli.train import distill_settings
from flow3d.core.pipeline import Pipeline, open_run
from flow3d.core.settings import load

runs = tempfile.TemporaryDirectory()  # use a real folder, such as "runs", to keep the models


def train_run(settings: Settings) -> Pipeline:
    """Train with these settings, and open the finished run."""
    folder = RunFolder.create(settings, Path(runs.name))
    begin = time.time()
    Pipeline(folder, say=lambda text: None).run()
    print(f"{settings.run.name}: {(time.time() - begin) / 60:.1f} minutes")
    return open_run(folder.path)


slow = train_run(load("configs/smoke.toml"))
fast = train_run(distill_settings(slow.folder.path))
print("changed:", fast.settings.distill)
print("looks for each shape:", slow.settings.sample.steps, "and", fast.settings.sample.steps)
```

Expected output:

```text
ch19: 1.9 minutes
ch19-fast: 0.5 minutes
changed: Distill(from_run='TEMP/ch19', generator='dense_flow', paths=2000, teacher_steps=24)
looks for each shape: 24 and 4
```

Training the student is much cheaper than training the teacher. It starts with a model that already knows furniture-sized shapes, and only learns to jump.

## Speed and quality, always together

A speed-up alone means nothing. A model that returns noise is very fast. So we always write down both. Teacher and student use the same noise for the same seed, so we can compare shape by shape:

- *Time*: seconds for one shape, with the decoder.
- *Same shape*: the overlap with the shape that the teacher makes in 24 steps.
- *Good*: the share of shapes that have a similar real shape. This is the simple test of chapter 07.

```python
import statistics

from flow3d.core.metrics import nearest_training_shape, overlap

COUNT = 128
training = slow.items("train").values


def try_model(run, steps: int) -> tuple[torch.Tensor, float]:
    """New shapes with a given number of steps, and the seconds for one shape."""
    if run is slow:
        run.generator.steps = steps
    run.sample(0, COUNT)  # the first call is always slower
    tries = [run.sample(5, COUNT) for _ in range(5)]
    return tries[0][0].values, statistics.median(seconds for _, seconds in tries) / COUNT


best, _ = try_model(slow, 24)
results = {}
for name, run, steps in [("teacher", slow, n) for n in (24, 8, 4, 2, 1)] + [("student", fast, 4)]:
    shapes, seconds = try_model(run, steps)
    good = (nearest_training_shape(shapes, training)[0] > 0.8).float().mean().item()
    results[name, steps] = [seconds, overlap(shapes, best).mean().item(), good, shapes]
print(f"{'':22}{'time':>9}{'same shape':>12}{'good':>7}")
for (name, steps), (seconds, alike, good, _) in results.items():
    words = f"{name}, {steps:2} step{'s' if steps > 1 else ' '}"
    print(f"{words:22}{seconds * 1000:7.1f} ms{alike:12.3f}{good:7.0%}")
```

Expected output:

```text
                           time  same shape   good
teacher, 24 steps         4.8 ms       0.992    77%
teacher,  8 steps         2.1 ms       0.913    75%
teacher,  4 steps         1.3 ms       0.833    70%
teacher,  2 steps         1.0 ms       0.747    70%
teacher,  1 step          0.8 ms       0.653    48%
student,  4 steps         1.3 ms       0.918    71%
```

Even the slow teacher does not get exactly 1.000 here. One of the 128 latents gives an empty shape, and nothing cannot overlap with nothing.

Draw the same numbers as a plot, with 0 as the goal. This is the best way to choose a number of steps: look for the place where the line gets flat. More steps to the right of it only cost time.

```python
from flow3d.core.pictures import make_sheet, shade
from flow3d.core.plots import line_plot

measured = [v for (name, _), v in results.items() if name == "teacher"]
teacher_rows = sorted((seconds * 1000, 1 - alike) for seconds, alike, *_ in measured)
times, missing = zip(*teacher_rows, strict=True)
mark = results["student", 4]
cross = ([mark[0] * 1000 * k for k in (0.9, 1.1)], [1 - mark[1]] * 2)
show(line_plot({"teacher": (times, missing), "student, 4 steps": cross},
               "Difference from the slow teacher", "milliseconds for one shape", "1 - overlap"),
     "tradeoff", "Quality against time, for the teacher and the student")  # fmt: skip
```

![Quality against time, for the teacher and the student](expected/images/tradeoff.png)

Then look at the shapes. Each column starts from the same noise:

```python
rows = [(f"{name}, {steps} steps", shade(results[name, steps][3][:8], 110))
        for name, steps in (("teacher", 24), ("teacher", 4), ("student", 4))]  # fmt: skip
show(make_sheet(rows), "shapes",
     "Eight shapes of the slow teacher, the hasty teacher and the student")  # fmt: skip
runs.cleanup()
```

![Eight shapes of the slow teacher, the hasty teacher and the student](expected/images/shapes.png)

Three lessons from the table:

- **First try the teacher with fewer steps.** This is free. Here, 8 steps are almost as good as 24. Distillation must beat *this* number, not the slow teacher.
- **The student wins when steps are few.** With 4 steps, it stays as close to the slow teacher as the teacher does with 8. For this small model, the gain is modest. With a photo, it is larger, because the guidance is baked in.
- **The time falls less than the number of steps.** The decoder also needs time, and it did not change. When the generator is fast, the decoder becomes the next thing to speed up.

## One step, or two, or four?

Our method is the simplest one: the student copies a path. Research has found stronger ideas, and most of them build on the picture that you now know:

| Method | Idea | Good to know |
|---|---|---|
| Copy the path (this chapter) | Learn the average arrow of each jump | Simple and stable. Best with 4 to 8 steps |
| Halve the steps again and again | A student with half the steps teaches the next one | Several short trainings, one after another |
| Learn average arrows directly (MeanFlow) | The network gets the start *and* the end of a jump | Needs no teacher, but the training is more delicate |
| Match the whole set of results | New shapes as a group must look like real ones. Single paths do not matter | Good with 1 or 2 steps. More parts, and variety can suffer |

FlashVDM uses such ideas for vector sets, and also makes the decoder much faster. If you need one single step, start there. For this course, 4 jumps are a good place to stop.

## Before and after

This table compares the photo model of chapter 11 with its student. The numbers come from the small models, measured with `flow3d eval --compare` on a laptop.

| | Teacher (chapter 11) | Student |
|---|---|---|
| Steps | 25 | 4 |
| Looks at the network for each shape | 50 | 4 |
| Strength of the guidance | Free to choose | Fixed |
| Extra training | – | 1.6 minutes |
| Time of the generator for one shape | 12.7 ms | 1.5 ms, 8.5 times as fast |
| Time for the whole shape | 23 ms | 11.5 ms, 2 times as fast |
| F-score with the object in the photo | 0.55 | 0.54, no real difference |
| Outline match with the photo | 0.83 | 0.83, no real difference |

The generator is much faster, and the test finds no loss of quality. But the whole shape is only 2 times as fast, because now the decoder takes most of the time. In the full-size model, the generator is a larger part of the work, so the gain should be larger, too. Nobody has measured this yet.

## The script

`script.py` does the same as the command. Give it a finished run of chapter 07, 10 or 11:

```bash
uv run flow3d train distill --teacher runs/m3-image-to-3d
uv run flow3d eval --run runs/m3-image-to-3d-fast --compare runs/m3-image-to-3d
```

The second line belongs to the first. It shows the gain in speed and the loss in quality in one table. Change the number of jumps with `sample.steps=2`, and the number of paths with `distill.paths=4000`.

```python
import argparse
from pathlib import Path

from flow3d.cli.train import distill_settings
from flow3d.core.pipeline import Pipeline
from flow3d.core.runs import RunFolder


def main(argv: list[str] | None = None) -> dict:
    """Train a fast copy of a finished run."""
    parser = argparse.ArgumentParser(description="Make a finished generator faster")
    parser.add_argument("--teacher", type=Path, required=True, help="a finished run folder")
    parser.add_argument("--jumps", type=int, default=4, help="looks at the network per shape")
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="where run folders go")
    args = parser.parse_args(argv)
    settings = distill_settings(args.teacher, [f"sample.steps={args.jumps}"])
    folder = RunFolder.create(settings, args.runs)
    report = Pipeline(folder).run()
    print(f"written: {folder.path}")
    return report
```

## Pitfalls

| Symptom | Likely cause | Fix |
|---|---|---|
| The student is fast, but [shapes break apart](../../gallery/README.md#floating_pieces) | Too few jumps | Use 4 or 8 jumps, and compare with the teacher at the same number of steps |
| The student is no better than the hasty teacher | Too few paths, or too few training steps | Double `distill.paths` first, then `train.steps` |
| The shapes ignore the photo | The teacher used a weak guidance, and the student copied it | Choose the best `sample.guidance` for the teacher, then distill again |
| The student makes the same mistakes as the teacher | It copies everything | Improve the teacher first. A student is rarely better than its teacher |
| Four times fewer steps, but not four times faster | The decoder takes most of the time now | Measure both parts, and speed up the slower one |

## Going bigger

| | This chapter | Baseline | Pro size |
|---|---|---|---|
| Teacher | Chapter 07, 1 million weights | M3, 60 million | 1 billion and more |
| Looks per shape | 25 → 4 | 100 → 4 | 100 → 1 to 5 |
| Saved paths | 2,000 | 20,000 | Made during the training |
| Space on disk for paths | 10 MB | 3.3 GB | – |
| Method | Copy the path | Copy the path | Match the whole set |

The baseline settings are in `configs/full.toml`. Nobody has run them yet, because they need the full M3 as a teacher.

## Recap

- The generator looks at its network many times for each shape, so the number of looks decides the time.
- Long steps along the first arrow miss the goal, because the paths are bent.
- A student learns the average arrow of each jump from the saved paths of a teacher.
- Guidance can be baked into the student, which halves the looks once more.
- Report speed and quality together, and compare with a teacher that takes fewer steps.

## Quiz

Answer first, then open the explanation.

**Question 1.** Why does a normal flow model make bad shapes with one single step?

- A. The first arrow points to an average of many shapes
- B. One step is too short to leave the noise
- C. The decoder needs several latents

<details><summary>Show the answer</summary>

- A is right. At the start, the model sees only noise. Its best guess lies in the middle of everything.
- B is wrong. One step covers the whole way from noise to data.
- C is wrong. The decoder always gets one latent, whatever the number of steps.

Read again: [Where the time goes](#where-the-time-goes).

</details>

**Question 2.** What does the student learn in this chapter?

- A. The arrow at the start of each step, like the teacher
- B. The finished shapes of the training set
- C. The average arrow of a whole jump

<details><summary>Show the answer</summary>

- A is wrong. Then it would be a copy with the same problem.
- B is wrong. It never sees them. It learns only from the paths of the teacher.
- C is right. Following the average arrow leads exactly to the next landmark, even when the path is bent.

Read again: [Where the time goes](#where-the-time-goes).

</details>

**Question 3.** The teacher asks its network twice per step, because it uses guidance. Why does the student ask only once?

- A. It ignores the photo
- B. Its lessons come from walks that already contain the guidance
- C. It has two networks

<details><summary>Show the answer</summary>

- A is wrong. It sees the photo in every jump.
- B is right. The landmarks lie where the guided teacher walked. So the guidance is baked in.
- C is wrong. It has one network of the same size as the teacher.

Read again: [A student for real generators](#a-student-for-real-generators).

</details>

**Question 4.** A student with 4 jumps is nearly as good as its teacher with 25 steps, and much faster. What else must you compare it with?

- A. Nothing else, the result is clear
- B. The teacher with 4 and with 8 steps
- C. A larger teacher

<details><summary>Show the answer</summary>

- A is wrong. Perhaps the teacher itself needs far fewer than 25 steps.
- B is right. This is the cheapest way to save time. Distillation is only useful when it beats it.
- C is wrong. A larger teacher answers another question.

Read again: [Speed and quality, always together](#speed-and-quality-always-together).

</details>

**Question 5.** You go from 100 looks at the network to 4, but the whole model is only 8 times faster. Why?

- A. The student has a larger network
- B. The distillation has failed
- C. The decoder takes as long as before

<details><summary>Show the answer</summary>

- A is wrong. Teacher and student have the same size.
- B is wrong. Failure would show in the quality, not in the time.
- C is right. Only the generator became faster. The rest of the time stays.

Read again: [Speed and quality, always together](#speed-and-quality-always-together).

</details>

## Exercises

The tasks are in [exercises.py](exercises.py), each with a hint. Worked answers are in [solutions.py](solutions.py).

| Task | Level | What you do |
|---|---|---|
| ch19.e1 | warm-up | Find the arrows of a student on paper |
| ch19.e2 | warm-up | Count the looks at the network for four models |
| ch19.e3 | core | Choose a number of steps from a plot |
| ch19.e4 | core | Calculate how fast the whole model can become |
| ch19.e5 | stretch | Teach a student with 2 jumps from a student with 4 |

## Further reading

- [Progressive distillation](https://arxiv.org/abs/2202.00512): halves the number of steps again and again.
- [MeanFlow](https://arxiv.org/abs/2505.13447): learns average arrows without a teacher.
- [Marginal-data transport distillation](https://arxiv.org/abs/2509.04406): brings 3D generators down to one or two steps.
- [FlashVDM](https://arxiv.org/abs/2503.16302): few steps and a fast decoder for vector sets.
- [Papers and tools for this course](../../docs/resources.md): the part about speed lists more.

**Next:** chapter 20 goes in the other direction. It shows how to plan larger models, and what several graphics cards can do.
