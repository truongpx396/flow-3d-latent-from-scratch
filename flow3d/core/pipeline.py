"""Joins the five stages: shapes, autoencoder, generator, decoder and report."""

import os
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F

from flow3d.core import estimate, stages
from flow3d.core.device import pick_device, seeded, set_seed
from flow3d.core.fit import TimeIsUp, averaged_weights, fit, seconds_per_step
from flow3d.core.prepared import Prepared, worth_saving
from flow3d.core.report import correct_hours
from flow3d.core.runs import RunFolder, helper
from flow3d.core.settings import Settings, SettingsError
from flow3d.core.stages import GridField, Latent
from flow3d.train.distributed import first_worker_first

ON_DEVICE = 2e9  # bytes of latents that may stay on a graphics card during the training


def join(parts: list[Latent]) -> Latent:
    """One batch from several. Shapes with fewer tokens are filled up, and the mask says so."""
    most = max(p.tokens.shape[1] for p in parts)

    def grow(name: str) -> torch.Tensor | None:
        """One tensor of all parts, filled up with zeros to the same length."""
        values = [getattr(p, name) for p in parts]
        if values[0] is None:
            return None
        return torch.cat([F.pad(v, (0, 0) * (v.ndim - 2) + (0, most - v.shape[1])) for v in values])

    return Latent(grow("tokens"), grow("coords"), grow("mask"))


def choose_device(name: str, settings: Settings) -> torch.device:
    """Smoke runs use the CPU unless told otherwise, so results match the lessons.

    The variable FLOW3D_DEVICE changes that for a whole lesson, such as on a cloud computer.
    """
    if name == "auto" and settings.run.size == "smoke":
        name = os.environ.get("FLOW3D_DEVICE", "cpu")
    return pick_device(name)


class Pipeline:
    """One run of the whole project, from shapes to report."""

    def __init__(
        self,
        run: RunFolder | Settings,
        device: str = "auto",
        model_id: str = "custom",
        say: Callable[[str], None] = print,
    ):
        # Settings alone are enough to estimate a run. Training needs a folder.
        self.folder = run if isinstance(run, RunFolder) else None
        self.settings, self.say = getattr(run, "settings", run), say
        self.device, self.model_id = choose_device(device, self.settings), model_id
        s = self.settings
        set_seed(s.run.seed)  # fixes the starting weights
        self.source = stages.build("shape_source", s.data.source, s)
        self.autoencoder = stages.build("autoencoder", s.autoencoder.name, s).to(self.device)
        self.generator = stages.build("generator", s.generator.name, s)
        if s.generator.pack > 1:
            from flow3d.models.sparse.packing import pack_models  # built in chapter 23

            pack_models(self.generator, s)
        self.generator.to(self.device)
        self.decoder = self._make_decoder(s.decoder.name)
        self.reporter = stages.build("reporter", s.reporter.name, s)
        self.stop_at: float | None = None  # when this session must save and stop
        self.runs = self.folder.path.parent if self.folder else None  # may hold prepared data
        self._items: dict[str, GridField] = {}
        self._scale: tuple[torch.Tensor, torch.Tensor] | None = None
        self._photos: dict[str, torch.Tensor] = {}
        self._spent: dict[str, float] = {}  # seconds that no training loop counts
        self._clock_runs = False

    @contextmanager
    def _timed(self, name: str) -> Iterator[None]:
        """Count the time of work between the trainings, such as "data" or "features"."""
        if self._clock_runs:  # inside of other work, whose clock runs already
            yield
            return
        self._clock_runs, start = True, time.perf_counter()
        try:
            yield
        finally:
            self._clock_runs = False
            self._spent[name] = self._spent.get(name, 0.0) + time.perf_counter() - start

    def _bank(self) -> None:
        """Write the counted time into the run folder."""
        for name, seconds in self._spent.items():
            self.folder.add_seconds(name, seconds)
        self._spent = {}

    def _make_decoder(self, name: str) -> stages.Decoder:
        """The part that writes files. Some have weights and go to the device."""
        decoder = stages.build("decoder", name, self.settings)
        return decoder.to(self.device) if decoder.trainable else decoder

    # ------------------------------------------------------------------ data

    def _prepared(self) -> Prepared | None:
        """Data that `--prepare-only` may have written beside the runs."""
        if self.runs is None or not worth_saving(self.settings):
            return None
        return Prepared(self.runs, self.settings)

    def items(self, split: str) -> GridField:
        """Shapes of a split, made once and kept."""
        if split not in self._items:
            with self._timed("data"):
                ready = self._prepared()
                found = None if ready is None else ready.shapes(split)
                self._items[split] = self.source.items(split) if found is None else found
        return self._items[split]

    def prepare_data(self) -> Path | None:
        """Make all shapes and photos and save them. None when that is not worth a file."""
        ready = self._prepared()
        if ready is None:
            return None
        for split in ("train", "test"):
            self.say(f"  making the {split} shapes and photos ...")
            ready.save(split, self.items(split), self.photos(split))
        return ready.folder

    def _batch(self, count: int, step: int, size: int = 0) -> torch.Tensor:
        """Which training shapes belong to a step. Depends only on the seed and the step."""
        source = seeded(self.settings.run.seed, step, 5)
        size = min(size or self.settings.train.batch_size, count)
        return torch.randint(0, count, (size,), generator=source)

    def photos(self, split: str) -> torch.Tensor | None:
        """What a photo-guided generator looks at: (shapes, photos, ...). None without photos."""
        if self.settings.condition.image_encoder == "none":
            return None
        if split not in self._photos:
            shapes = self.items(split)
            # The first worker may keep its results in a file for the others.
            with self._timed("features"), first_worker_first():
                ready = self._prepared()
                found = None if ready is None else ready.photos(split)
                if found is None:
                    found = self.generator.photos(
                        self.source, shapes, split, self.settings, self.device
                    )
                self._photos[split] = found.to(self.device)
        return self._photos[split]

    # ------------------------------------------------------------------ training

    def _autoencoder_loss(self, model, step: int) -> torch.Tensor:
        shapes = self.items("train")
        return model.loss(shapes[self._batch(len(shapes), step)].to(self.device))

    def train_autoencoder(self) -> None:
        """Train the autoencoder, if it has anything to learn and no other run has done it."""
        if self.autoencoder.trainable and self.settings.autoencoder.from_run:
            self._take_autoencoder(RunFolder(Path(self.settings.autoencoder.from_run)))
        elif self.autoencoder.trainable:
            steps = self.settings.train.autoencoder_steps or self.settings.train.steps
            fit(
                self.folder,
                "autoencoder",
                self.autoencoder,
                self._autoencoder_loss,
                self.settings,
                steps,
                self.source.card,
                self.say,
                self.stop_at,
            )
        self.autoencoder.eval()

    def _take_autoencoder(self, other: RunFolder) -> None:
        """Copy the trained autoencoder of another run into this one."""
        if not self.folder.finished("autoencoder"):
            if not other.finished("autoencoder"):
                raise SettingsError(f"{other.path} has no finished autoencoder")
            theirs, ours = other.settings.autoencoder, self.settings.autoencoder
            if replace(theirs, from_run="") != replace(ours, from_run=""):
                raise SettingsError(
                    f"[autoencoder] must be the same as in {other.path / 'settings.toml'}"
                )
            self._copy("autoencoder", other)
        self.autoencoder.load_state_dict(averaged_weights(self.folder.load("autoencoder")[0]))
        self.say(f"  autoencoder: taken from {other.path}")

    def _copy(self, stage: str, other: RunFolder) -> None:
        """Copy the averaged weights of a finished stage from another run."""
        tensors, facts = other.load(stage)
        kept = {k: v for k, v in tensors.items() if k.startswith("average.")}
        self.folder.save(stage, int(facts["step"]), kept, self.source.card)
        self.folder.finish(stage)

    def _take_structure(self) -> None:
        """Copy both structure models of another run, so that only the detail is left to train."""
        ours = self.settings.structure
        if ours is None or not ours.from_run:
            return
        other = RunFolder(Path(ours.from_run))
        theirs = other.settings.structure
        if theirs is None or replace(theirs, from_run="") != replace(ours, from_run=""):
            raise SettingsError(
                f"[structure] must be the same as in {other.path / 'settings.toml'}"
            )
        for stage in ("structure_autoencoder", "structure_generator"):
            if not self.folder.finished(stage):
                if not other.finished(stage):
                    raise SettingsError(f"{other.path} has no finished {stage}")
                self._copy(stage, other)
        self.say(f"  structure: taken from {other.path}")

    @torch.no_grad()
    def latents(self, scaled: bool = True) -> Latent:
        """Encode every training shape once. Scale each channel when the autoencoder asks for it."""
        shapes, parts = self.items("train"), []
        for start in range(0, len(shapes), 128):
            chosen = shapes[slice(start, start + 128)].to(self.device)
            parts.append(self.autoencoder.encode(chosen))
        tokens = sum(p.tokens.shape[0] for p in parts) * max(p.tokens.shape[1] for p in parts)
        if tokens * parts[0].tokens.shape[2] * 4 > ON_DEVICE:
            parts = [p.to("cpu") for p in parts]  # a large set waits in the normal memory
        latent = join(parts)
        if scaled and getattr(self.autoencoder, "normalize_latents", True):
            real = (
                latent.tokens.flatten(0, 1) if latent.mask is None else latent.tokens[latent.mask]
            )
            mean, std = self.generator.scale or (real.mean(0), real.std(0).clamp(min=1e-6))
            mean, std = (x.to(latent.tokens.device) for x in (mean, std))
            self._scale = (mean.to(self.device), std.to(self.device))
            latent = replace(latent, tokens=(latent.tokens - mean) / std, mean=mean, std=std)
        return latent

    def _steps(self, stage: str) -> int:
        """How many steps a stage gets. Autoencoders and splat decoders have their own number."""
        t, early = self.settings.train, "autoencoder" in stage or stage == "splats"
        own = {"structure_generator": t.structure_steps, "material_generator": t.material_steps}
        return (t.autoencoder_steps if early else own.get(stage, 0)) or t.steps

    def _batch_size(self, stage: str) -> int:
        """How many shapes a stage sees in one step."""
        t = self.settings.train
        return (t.structure_batch if stage == "structure_generator" else 0) or t.batch_size

    def train_decoder(self, name: str = "") -> None:
        """Train a decoder that learns, such as "splats". It may be added to a finished run."""
        name = name or self.settings.decoder.name
        set_seed(self.settings.run.seed)
        decoder = self.decoder if name == self.settings.decoder.name else self._make_decoder(name)
        if not decoder.trainable:
            return
        steps = self._steps(name)
        if self.folder.finished(name) and self.folder.steps_done(name) >= steps:
            self.say(f"  {name}: already trained, skipping")
        else:
            shapes = self.items("train")
            with self._timed("features"):
                latent, pictures = self.latents(scaled=False), decoder.pictures(shapes)
            self._bank()

            def loss(model, step: int) -> torch.Tensor:
                """A few objects, compared with their pictures."""
                picked = self._batch(len(shapes), step)
                some = latent[picked.to(latent.tokens.device)].to(self.device)
                return model.loss(some, shapes[picked].to(self.device), pictures[picked])

            card, stop = self.source.card, self.stop_at
            fit(self.folder, name, decoder, loss, self.settings, steps, card, self.say, stop)
        if decoder is self.decoder:
            self.decoder = self.trained_decoder(name)

    def trained_decoder(self, name: str) -> stages.Decoder:
        """A decoder that is ready to use. One that learns gets its weights from this run."""
        decoder = self._make_decoder(name)
        if decoder.trainable:
            if not self.folder.finished(name):
                raise SettingsError(
                    f"{self.folder.path} has no trained decoder for {name}. Add it with: "
                    f"flow3d train {name} --resume {self.folder.path}"
                )
            decoder.load_state_dict(averaged_weights(self.folder.load(name)[0]))
            decoder.eval()
        return decoder

    def train_generator(self, last: str = "generator") -> None:
        """Train the generator on latents that are computed once and kept.

        A generator may have several parts. `last` is the stage after which training ends.
        """
        self._take_structure()
        with self._timed("features"):
            latent, photos = self.latents(), self.photos("train")
        self._bank()
        if self._scale is not None:
            named = {"mean": self._scale[0], "std": self._scale[1]}
            self.folder.save("latent_scale", 0, named, self.source.card)
        if not self.folder.finished("generator"):
            with first_worker_first():
                self.generator.prepare(latent, photos, self.folder.path / "checkpoints")

        for stage, part, measure in self.generator.parts():
            steps, size = self._steps(stage), self._batch_size(stage)

            def loss(model, step: int, measure=measure, steps=steps, size=size) -> torch.Tensor:
                picked = self._batch(len(latent), step, size)
                some = latent[picked.to(latent.tokens.device)].to(self.device)
                picked = picked.to(self.device)
                model.progress = step / (steps * self.settings.train.accumulate)
                seen = None
                if photos is not None:  # one random photo of each shape
                    which = torch.randint(0, photos.shape[1], (len(picked),), device=self.device)
                    seen = photos[picked, which]
                return measure(model, some, seen)

            fit(
                self.folder,
                stage,
                part,
                loss,
                self.settings,
                steps,
                self.source.card,
                self.say,
                self.stop_at,
            )
            part.eval()
            if stage == last:
                break
        self.generator.eval()

    def estimate(self, also: str = "") -> estimate.Estimate:
        """Time a few steps of each part, and add up the whole run.

        also: "splats" when a splat decoder will be trained after the run.
        """
        t, shapes = self.settings.train, self.items("train")
        total = estimate.Estimate(0.0, 0.0, 0.0)
        parts = []

        def left(stage: str) -> bool:
            return self.folder is None or not self.folder.finished(stage)

        def done(stage: str) -> int:
            return 0 if self.folder is None else self.folder.steps_done(stage)

        ready = not self.autoencoder.trainable or self.settings.autoencoder.from_run
        if not ready and left("autoencoder"):
            steps = max(0, self._steps("autoencoder") - done("autoencoder"))
            parts.append(("autoencoder", self.autoencoder, self._autoencoder_loss, steps))
        extra = self.decoder if self.decoder.trainable else None
        if extra is None and "splats" in (t.stage, also):
            extra = self._make_decoder("splats")
        if extra is not None and t.stage != "autoencoder" and left("splats"):
            few = shapes[slice(0, min(4, t.batch_size, len(shapes)))].to(self.device)
            with torch.no_grad():
                codes = self.autoencoder.encode(few)
            pictures = extra.pictures(few)

            def draw_and_compare(model, step: int) -> torch.Tensor:
                return model.loss(codes, few, pictures)

            grow = t.batch_size / len(few)  # the time follows the number of objects
            steps = max(0, self._steps("splats") - done("splats"))
            parts.append(("splats", extra, draw_and_compare, round(steps * grow)))
        names = [stage for stage, *_ in self.generator.parts()]
        names = names[: names.index(t.stage) + 1] if t.stage in names else []
        if any(left(stage) for stage in names):
            some = shapes[slice(0, 8)].to(self.device)
            with torch.no_grad():
                known = self.autoencoder.encode(some)
            photos = self.photos("train")

            def fake_batch(size: int) -> tuple:
                """As many shapes as in a real step, with random tokens."""
                repeat = torch.arange(min(size, len(shapes)), device=self.device) % len(some)
                fake = known[repeat].with_tokens(torch.randn_like(known.tokens[repeat]))
                return fake, None if photos is None else photos[repeat, 0]

            fake, seen = fake_batch(t.batch_size)
            taken = self.settings.structure is not None and self.settings.structure.from_run
            if left("generator"):
                total.minutes += self.generator.preparation_seconds(fake, seen) / 60
            for stage, part, measure in self.generator.parts():
                if stage in names and left(stage) and not (taken and "structure" in stage):
                    batch = fake_batch(self._batch_size(stage))

                    def loss(model, step: int, measure=measure, batch=batch) -> torch.Tensor:
                        return measure(model, *batch)

                    parts.append((stage, part, loss, max(0, self._steps(stage) - done(stage))))
        for stage, model, loss, steps in parts:
            seconds = seconds_per_step(model, loss) * t.accumulate  # each part is one batch
            e = estimate.from_steps(seconds, steps, model, shapes.memory())
            total.minutes += e.minutes
            total.stages[stage] = e.minutes
            frozen = 0 if model is self.autoencoder else self.generator.frozen_bytes / 1e9
            total.memory_gb = max(total.memory_gb, e.memory_gb + frozen)
            total.disk_gb += e.disk_gb
        if self.device.type == "cuda":  # here we can look, and do not have to guess
            used = torch.cuda.max_memory_allocated(self.device)
            weights = max((sum(p.numel() for p in m.parameters()) for _, m, *_ in parts), default=0)
            total.memory_gb = (used + 8 * weights) / 1e9 + 0.7  # also what the optimizer keeps
        total.minutes += 0.5  # shapes, pictures and the report
        return total

    # ------------------------------------------------------------------ using the result

    def load(self) -> None:
        """Load the trained parts of a finished run."""
        if self.folder.state != "done":
            raise SettingsError(
                f"{self.folder.path} is not finished ({self.folder.state}). Continue it with "
                f"flow3d train generator --resume {self.folder.path}"
            )
        models = [(stage, part) for stage, part, _ in self.generator.parts()]
        if self.autoencoder.trainable:
            models.insert(0, ("autoencoder", self.autoencoder))
        for name, model in models:
            tensors, _ = self.folder.load(name)
            model.load_state_dict(averaged_weights(tensors))
            model.eval()
        self.decoder = self.trained_decoder(self.settings.decoder.name)
        if self.folder.checkpoint("latent_scale").exists():
            scale, _ = self.folder.load("latent_scale")
            self._scale = (scale["mean"].to(self.device), scale["std"].to(self.device))

    @torch.no_grad()
    def rebuild(self, shapes: GridField) -> GridField:
        """Squeeze and unpack shapes, to see what the autoencoder loses."""
        return self.unpack(self.autoencoder.encode(shapes.to(self.device)))

    @staticmethod
    def _result(field: stages.Field, latent: Latent) -> stages.Field:
        """Plain shapes become full grids. Shapes with materials keep them.

        Tokens with cells travel along in `extra`, for decoders that read them.
        """
        painted = type(field).materials is not stages.Field.materials
        field = field.to("cpu") if painted else GridField(field.values.cpu())
        if latent.coords is not None and latent.mask is not None:
            known = {"tokens": latent.raw(), "coords": latent.coords, "mask": latent.mask}
            field.extra = field.extra | {name: v.cpu() for name, v in known.items()}
        return field

    def _photos_for(self, count: int, condition):
        """The given photos. Without any, a photo-guided generator gets those of the test shapes."""
        if condition is None and self.photos("test") is not None:
            photos = self.photos("test")
            condition = photos[torch.arange(count) % len(photos), 0]
        return condition

    @torch.no_grad()
    def new_latent(self, seed: int, count: int, condition=None) -> Latent:
        """New latents from the generator, with their scale."""
        condition = self._photos_for(count, condition)
        latent = self.generator.sample(condition, seed, count)
        if self._scale is not None:
            latent.mean, latent.std = self._scale
        return latent

    @torch.no_grad()
    def unpack(self, latent: Latent) -> GridField:
        """Turn latents into shapes."""
        return self._result(self.autoencoder.decode(latent), latent)

    def sample(self, seed: int, count: int, condition=None) -> tuple[GridField, float]:
        """New shapes, and the seconds it took to make them.

        A photo-guided generator gets the first photos of the test shapes, unless it is told more.
        """
        condition = self._photos_for(count, condition)  # before the clock starts
        start = time.perf_counter()
        field = self.unpack(self.new_latent(seed, count, condition))
        return field, time.perf_counter() - start

    def peak_memory_gb(self) -> float:
        """The most memory used so far: on the GPU if there is one, otherwise by this program."""
        if self.device.type == "cuda":
            return round(torch.cuda.max_memory_allocated(self.device) / 1e9, 2)
        try:
            import resource
            import sys
        except ImportError:  # Windows has no such counter
            return 0.0
        used = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(used / (1e9 if sys.platform == "darwin" else 1e6), 2)

    def run(self) -> dict | None:
        """Train what is left, then write the report. Finished stages are skipped.

        With train.stage = "autoencoder" the run stops there, ready to be resumed. The same holds
        for the other models of a generator with several parts, such as "structure_generator".
        """
        last = self.settings.train.stage
        known = ["autoencoder", "splats"] + [stage for stage, *_ in self.generator.parts()]
        if last not in known:
            raise SettingsError(f"train.stage must be one of {', '.join(known)}, not {last!r}")
        self.folder.set_state("running")
        try:
            self.train_autoencoder()
            if last != "autoencoder":
                self.train_decoder("splats" if last == "splats" else "")
            if last not in ("autoencoder", "splats"):
                self.train_generator(last)
            if last != "generator":
                self.folder.set_state("stopped")
                self.say(f"  next: flow3d train generator --resume {self.folder.path}")
                return None
            if helper():  # the first worker writes the report
                return None
            self._bank()
            self.say("  report: scoring and drawing")
            with self._timed("report"):
                report = self.reporter.report(self)
            self._bank()
            report = correct_hours(self.folder, report)
        except (KeyboardInterrupt, TimeIsUp):
            self.folder.set_state("stopped")
            raise
        except BaseException:
            self.folder.set_state("failed")
            raise
        finally:
            self._bank()
        self.folder.finish("report")
        self.folder.set_state("done")
        self.folder.drop_older()
        return report


def open_run(path: Path | str, device: str = "auto") -> Pipeline:
    """Open a finished run, ready to make new shapes."""
    pipeline = Pipeline(RunFolder(Path(path)), device)
    pipeline.load()
    return pipeline
