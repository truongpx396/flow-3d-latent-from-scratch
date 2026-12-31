"""Settings files: every rule in contracts/config-schema.md."""

import pytest

from flow3d.core import settings as st

GOOD = {"run": {"seed": 0}}


def write(path, text):
    path.write_text(text, encoding="utf-8")
    return path


def test_defaults_are_valid_and_survive_saving(tmp_path):
    s = st.from_dict(GOOD)
    again = st.load(s.save(tmp_path / "settings.toml"))
    assert again == s
    assert again.sha256() == s.sha256()


def test_the_fingerprint_changes_with_any_setting():
    assert st.from_dict(GOOD).sha256() != st.from_dict({"run": {"seed": 1}}).sha256()


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"run": {"seed": 0}, "trian": {}}, "Did you mean 'train'"),
        ({"run": {"seed": 0}, "train": {"batchsize": 8}}, "Did you mean 'batch_size'"),
        ({"run": {"seed": 0}, "train": {"batch_size": "8"}}, "must be int"),
        ({"run": {"seed": 0}, "train": {"batch_size": True}}, "must be int"),
        ({"run": {"seed": 0}, "train": {"batch_size": 0}}, "more than 0"),
        ({"run": {}}, "run.seed is required"),
        ({"run": {"seed": 0, "size": "huge"}}, "run.size must be one of"),
        ({"run": {"seed": 0}, "train": {"save_every_minutes": 20}}, "15 or less"),
        ({"run": {"seed": 0}, "generator": {"width": 100, "heads": 6}}, "divide evenly"),
        ({"run": {"seed": 0}, "generator": {"name": "two_stage"}}, "[structure] is needed"),
        ({"run": {"seed": 0}, "structure": {}}, "[structure] is needed"),
        ({"run": {"seed": 0}, "data": {"source": "pack"}}, "must not need a download"),
        ({"run": {"seed": 0}, "condition": {"image_encoder": "reused:x"}}, "components.toml"),
        ({"run": {"seed": 0}, "condition": {"image_encoder": "dino"}}, "image_encoder must be"),
    ],
)
def test_mistakes_give_a_clear_message(raw, message):
    with pytest.raises(st.SettingsError) as problem:
        st.from_dict(raw)
    assert message in str(problem.value)


def test_whole_numbers_are_accepted_as_decimals():
    s = st.from_dict({"run": {"seed": 0}, "train": {"max_minutes": 7}})
    assert s.train.max_minutes == 7.0


def test_command_line_changes_win_over_the_file(tmp_path):
    path = write(tmp_path / "a.toml", "[run]\nseed = 0\n[train]\nsteps = 5\n")
    s = st.load(path, ["train.steps=9", "run.name=mine", "optim.lr=3e-4"])
    assert (s.train.steps, s.run.name, s.optim.lr) == (9, "mine", 3e-4)
    with pytest.raises(st.SettingsError, match="section.name=value"):
        st.load(path, ["steps=9"])


def test_extends_works_for_two_levels_only(tmp_path):
    write(tmp_path / "base.toml", "[run]\nseed = 3\n[train]\nsteps = 5\nbatch_size = 2\n")
    middle = write(tmp_path / "mid.toml", 'extends = "base.toml"\n[train]\nsteps = 7\n')
    s = st.load(middle)
    assert (s.run.seed, s.train.steps, s.train.batch_size) == (3, 7, 2)
    top = write(tmp_path / "top.toml", 'extends = "mid.toml"\n[train]\nbatch_size = 3\n')
    s = st.load(top)
    assert (s.run.seed, s.train.steps, s.train.batch_size) == (3, 7, 3)
    with pytest.raises(st.SettingsError, match="two levels"):
        st.load(write(tmp_path / "over.toml", 'extends = "top.toml"\n'))
