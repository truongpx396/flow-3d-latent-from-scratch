"""The student against the teacher: on paper, in 2D and in the pipeline."""

import json

import pytest
import torch

from flow3d.cli.train import distill_settings
from flow3d.core.device import seeded
from flow3d.core.pipeline import Pipeline, open_run
from flow3d.core.runs import RunFolder
from flow3d.core.settings import SettingsError, from_dict
from flow3d.core.stages import Latent
from flow3d.distill.few_step import Lessons, check_kind, open_teacher, same_model
from flow3d.distill.landmarks import jump_loss, walk_with_landmarks
from flow3d.flow.sampler import euler

ARROWS = torch.tensor([4.0, 2.0, 1.0, 1.0])


def paper(x, t):
    return ARROWS[(t * 4).long()][:, None]


def bend(x, t, condition=None):
    """A path with a bend: the arrow depends on the place and the time."""
    return torch.stack([x[:, 1] + t, -x[:, 0]], dim=1)


def test_the_example_from_the_paper():
    marks = walk_with_landmarks(paper, torch.zeros(1, 1), 4, 2)[0, :, 0]
    assert marks.tolist() == [0, 1.5, 2]
    assert ((marks[1:] - marks[:-1]) * 2).tolist() == [3, 1]
    assert walk_with_landmarks(paper, torch.zeros(1, 1), 2, 1)[0, -1, 0] == 2.5


def test_the_walk_agrees_with_euler():
    noise = torch.randn(5, 2, generator=seeded(0))
    marks = walk_with_landmarks(bend, noise, 12, 3)
    assert marks.shape == (5, 4, 2) and torch.equal(marks[:, 0], noise)
    assert torch.allclose(marks[:, -1], euler(bend, noise, 12))


def test_steps_must_fit_the_jumps():
    with pytest.raises(ValueError, match="cannot be divided"):
        walk_with_landmarks(bend, torch.zeros(1, 2), 10, 4)


def test_the_loss_is_zero_for_the_average_arrow_only():
    marks = walk_with_landmarks(bend, torch.randn(1, 2, generator=seeded(1)), 24, 3).repeat(64, 1, 1)
    right = (marks[0, 1:] - marks[0, :-1]) * 3
    assert jump_loss(lambda x, t: right[(t * 3).round().long()], marks) < 1e-10
    assert jump_loss(bend, marks) > 1e-3  # the arrow at the start of a jump is not enough


# ---------------------------------------------------------------------------------- the pipeline

TINY = {
    "run": {"name": "tiny", "seed": 0},
    "data": {"source": "toy_furniture", "grid": 16, "train_shapes": 16, "test_shapes": 8},
    "autoencoder": {"name": "dense", "latent_tokens": 8, "latent_channels": 4, "width": 8},
    "generator": {"name": "dense_flow", "width": 32, "layers": 1, "heads": 2, "predict": "velocity"},
    "train": {"steps": 8, "batch_size": 8, "overfit_first": False},
    "sample": {"steps": 6, "count": 8},
}
PHOTO = {
    "autoencoder": {"name": "vecset", "latent_tokens": 8, "latent_channels": 4, "width": 32,
                    "layers": 1, "points": 32},
    "generator": {"name": "photo_flow", "width": 32, "layers": 1, "heads": 2,
                  "predict": "velocity", "grow_from": 4},
    "condition": {"image_encoder": "scratch:tiny"},
}  # fmt: skip


def quiet(text):
    pass


def make_run(folder, **more):
    run = RunFolder.create(from_dict(TINY | more), folder)
    Pipeline(run, say=quiet).run()
    return run.path


@pytest.fixture(scope="module", params=["dense_flow", "photo_flow"])
def teacher(request, tmp_path_factory):
    more = PHOTO if request.param == "photo_flow" else {}
    guided = {"sample": {"steps": 6, "count": 8, "guidance": 3.0}} if more else {}
    return make_run(tmp_path_factory.mktemp(request.param), **more, **guided)


def fast_run(teacher, folder, *changes):
    settings = distill_settings(teacher, ["distill.paths=20", "distill.teacher_steps=6",
                                          "sample.steps=2", *changes])  # fmt: skip
    return Pipeline(RunFolder.create(settings, folder), say=quiet)


def test_a_student_is_trained_saved_and_opened(teacher, tmp_path):
    fast = fast_run(teacher, tmp_path)
    assert fast.settings.run.name == "tiny-fast" and fast.settings.train.steps == 2
    report = fast.run()
    assert report["speed"]["sampling_steps"] == 2
    again = open_run(fast.folder.path)
    assert torch.equal(again.sample(3, 4)[0].values, fast.sample(3, 4)[0].values)
    assert json.loads((fast.folder.path / "state.json").read_text())["state"] == "done"


def test_the_landmarks_are_the_shapes_of_the_teacher(teacher, tmp_path):
    """The end of a path is what the teacher's own `sample` makes, with photos and guidance."""
    fast = fast_run(teacher, tmp_path)
    fast.train_autoencoder()
    latent, photos = fast.latents(), fast.photos("train")
    fast.generator.prepare(latent, photos, tmp_path)
    paths = fast.generator.lessons.paths
    assert paths["landmarks"].shape[:2] == (20, 3)
    slow = open_teacher(fast.settings, fast.device)
    assert not slow.training and same_model(fast.settings) is not slow
    slow.steps, some = 6, slice(0, 8)
    seen = None if photos is None else photos[paths["row"][some], paths["view"][some]]
    noise = paths["landmarks"][some, 0].float()
    original = torch.randn
    try:  # let `sample` start from the same noise
        torch.randn = lambda *a, **k: noise
        ends = slow.sample(seen, 0, 8).tokens
    finally:
        torch.randn = original
    assert torch.allclose(paths["landmarks"][some, -1].float(), ends, atol=2e-2)


def test_with_equal_steps_the_copy_is_perfect_from_the_start(tmp_path):
    """Jumps as short as the teacher's steps: the average arrow is the teacher's arrow."""
    teacher = make_run(tmp_path)
    fast = fast_run(teacher, tmp_path, "sample.steps=6")
    fast.train_autoencoder()
    latent = fast.latents()
    fast.generator.prepare(latent, None, tmp_path)
    fast.generator.eval()
    assert fast.generator.loss(latent[slice(0, 8)]) < 1e-5
    slow = open_run(teacher)  # its settings have 6 steps, too
    ours, theirs = (g.sample(None, 1, 4).tokens for g in (fast.generator, slow.generator))
    assert torch.allclose(ours, theirs, atol=1e-5)


def test_a_resumed_run_keeps_its_paths(teacher, tmp_path, monkeypatch):
    fast = fast_run(teacher, tmp_path)
    fast.train_autoencoder()
    latent, photos = fast.latents(), fast.photos("train")
    fast.generator.prepare(latent, photos, tmp_path)
    first = fast.generator.lessons.paths["landmarks"]

    def fail(*_):
        raise AssertionError("the teacher walked again")

    monkeypatch.setattr("flow3d.distill.few_step.walk_with_landmarks", fail)
    fast.generator.prepare(latent, photos, tmp_path)
    assert torch.equal(first, fast.generator.lessons.paths["landmarks"])


def test_one_path_can_be_learned_by_heart(tmp_path):
    fast = fast_run(make_run(tmp_path), tmp_path)
    path = {"landmarks": torch.randn(1, 3, 8, 4, generator=seeded(0)), "row": torch.zeros(1).long()}
    fast.generator.lessons = Lessons(path, None)
    student, batch = fast.generator.student.train(), Latent(torch.zeros(16, 8, 4))
    optimizer, losses = torch.optim.Adam(student.parameters(), lr=5e-3), []
    for _ in range(300):
        optimizer.zero_grad()
        loss = fast.generator.loss(batch)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.05 * losses[0]


def test_the_estimate_knows_the_walks_of_the_teacher(teacher, tmp_path):
    fast = fast_run(teacher, tmp_path, "distill.paths=1000")
    some = Latent(torch.randn(8, 8, 4))
    photos = fast.photos("train")
    photo = None if photos is None else photos[:8, 0]
    assert fast.generator.preparation_seconds(some, photo) > 0
    assert fast.estimate().minutes > 0


def test_wrong_teachers_get_a_clear_answer(teacher, tmp_path):
    with pytest.raises(SettingsError, match="not a run folder"):
        distill_settings(tmp_path / "nowhere")
    with pytest.raises(SettingsError, match="multiple"):
        distill_settings(teacher, ["sample.steps=5"])
    fast = fast_run(teacher, tmp_path, "data.train_shapes=12")
    with pytest.raises(SettingsError, match=r"\[data\] must be the same"):
        open_teacher(fast.settings, "cpu")
    for name in ("two_stage", "three_stage"):
        with pytest.raises(SettingsError, match="cannot copy"):
            check_kind(name)
    with pytest.raises(SettingsError, match=r"\[distill\] is needed"):
        from_dict(TINY | {"generator": {"name": "few_step"}})
