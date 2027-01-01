"""Commands: exit codes, clear messages, resuming, and a page that works offline."""

import json

import pytest
import torch
from safetensors.torch import load_file

from flow3d.cli.doctor import suggest_track
from flow3d.cli.main import COMING, COMMANDS, main
from flow3d.core.conventions import l_shape_mesh, write_mesh
from flow3d.core.estimate import Estimate

TINY = """
[run]
name = "tiny"
seed = 0
[data]
train_shapes = 16
test_shapes = 8
[generator]
width = 48
layers = 1
heads = 4
[train]
steps = 4
batch_size = 4
overfit_first = false
[sample]
steps = 2
count = 2
"""


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "tiny.toml"
    path.write_text(TINY, encoding="utf-8")
    return path


def train(config, *more):
    runs = config.parent / "runs"
    return main(["train", "generator", "--config", str(config), "--runs", str(runs), *more])


def test_train_then_sample(config, capsys):
    assert train(config) == 0
    run = config.parent / "runs" / "tiny"
    assert (run / "report.json").exists()
    code = main(["sample", "--run", str(run), "--seed", "3", "--count", "2"])
    assert code == 0 and (run / "samples/seed-3/shapes.png").exists()


def test_export_a_clean_mesh(config, tmp_path, capsys):
    """The report names what changed. Wrong wishes get a clear answer."""
    from flow3d.core.conventions import read_mesh

    assert train(config, "train.steps=60", "optim.lr=0.01") == 0
    run = config.parent / "runs" / "tiny"
    export = ["export", "--run", str(run), "--out", str(tmp_path / "files")]
    capsys.readouterr()
    code, shown = main([*export, "--faces", "200", "--count", "2"]), capsys.readouterr().out
    files = sorted((tmp_path / "files").glob("*.glb"))
    assert code == (0 if files else 1) and f"{len(files)} of 2 files written" in shown
    for file in files:
        assert 0 < len(read_mesh(file).faces) <= 200
    assert "average gap in %" in shown or not files
    assert main([*export, "--format", "ply", "--faces", "200"]) == 2
    assert "only for --format glb" in capsys.readouterr().err
    assert main([*export, "--faces", "0"]) == 2
    assert main([*export, "--format", "ply"]) == 2  # these tokens have no places
    assert "splats need" in capsys.readouterr().err


def test_sample_from_a_photo(config, capsys):
    from flow3d.cli.milestone import CONFIGS, ROOT

    photo = ROOT / "chapters/ch11_image_to_3d/photos/chair.jpg"
    assert all((ROOT / path).exists() for path in CONFIGS.values()) and "m3" in CONFIGS
    follow = ["generator.name=photo_flow", "condition.image_encoder=scratch:tiny"]
    assert train(config, "autoencoder.name=vecset", "data.source=toy_furniture", *follow) == 0
    run = config.parent / "runs" / "tiny"
    ask = ["sample", "--run", str(run), "--count", "2", "--image"]
    assert main([*ask, str(photo)]) == 0
    assert (run / "samples/chair-seed-0/shapes.png").exists()
    assert json.loads((run / "report.json").read_text(encoding="utf-8"))["reused_parts"] == []
    assert main([*ask, "missing.jpg"]) == 2
    assert "missing.jpg was not found" in capsys.readouterr().err


def test_eval_distill_and_demo(config, monkeypatch, capsys):
    """One photo model gets a report, a fast copy, a fair comparison, a people test and a page."""
    more = ["data.test_shapes=48"]  # the people test needs several of each kind
    follow = ["generator.name=photo_flow", "condition.image_encoder=scratch:tiny"]
    assert (
        train(config, "autoencoder.name=vecset", "data.source=toy_furniture", *follow, *more) == 0
    )
    run = config.parent / "runs" / "tiny"
    assert main(["eval", "--run", str(run)]) == 0
    assert (run / "images/report.png").exists()
    fast = ["train", "distill", "--teacher", str(run), "--runs", str(run.parent)]
    assert main([*fast, "distill.paths=8", "distill.teacher_steps=4", "sample.steps=2"]) == 0
    copy = run.parent / "tiny-fast"
    capsys.readouterr()
    compare = ["eval", "--run", str(copy), "--compare", str(run), "--count", "8", "--seeds", "1"]
    assert main(compare) == 0
    shown = capsys.readouterr().out
    assert "generator alone:" in shown and "times as fast" in shown
    assert len(json.loads((copy / "comparison.json").read_text(encoding="utf-8"))["scores"]) > 3
    assert main(["eval", "--run", str(run), "--people", "2"]) == 0
    assert (run / "people/items.csv").exists()
    assert main(["train", "distill", "--teacher", str(copy)]) == 2
    assert "fast copy already" in capsys.readouterr().err

    from http.server import ThreadingHTTPServer

    monkeypatch.setattr(ThreadingHTTPServer, "serve_forever", lambda self: None)
    assert main(["demo", "--run", str(run), "--port", "0", "--no-open"]) == 0
    shown = capsys.readouterr().out
    assert "http://127.0.0.1:" in shown and "chair" in shown


def test_finetune_and_compare_with_the_base(config, capsys):
    """A finished run learns something new, and one command shows before and after."""
    parts = ["generator.name=vecset_flow", "autoencoder.name=vecset", "data.source=toy_furniture"]
    assert train(config, *parts, "data.categories=['table','lamp']") == 0
    run = config.parent / "runs" / "tiny"
    tune = ["train", "finetune", "--base", str(run), "--runs", str(run.parent)]
    assert main(tune) == 2
    assert "new shapes are missing" in capsys.readouterr().err
    assert main([*tune, "data.categories=['chair']", "finetune.rank=2", "train.steps=4"]) == 0
    new = run.parent / "tiny-tuned"
    assert "--compare base" in capsys.readouterr().out
    weights = [f.stat().st_size for f in (new / "checkpoints").rglob("generator*")]
    old = [f.stat().st_size for f in (run / "checkpoints").rglob("generator*")]
    assert max(weights) < max(old) / 2, "only the additions are saved"
    compare = ["eval", "--run", str(new), "--compare", "base", "--count", "8", "--seeds", "1"]
    assert main(compare) == 0
    assert (new / "comparison.json").exists()
    assert main(["train", "finetune", "--base", str(new), "data.categories=['bed']"]) == 2
    assert "cannot be fine-tuned" in capsys.readouterr().err


def test_a_model_without_photos_cannot_follow_one(config, capsys):
    from flow3d.cli.milestone import ROOT

    photo = ROOT / "chapters/ch11_image_to_3d/photos/chair.jpg"
    assert train(config) == 0
    run = config.parent / "runs" / "tiny"
    assert main(["sample", "--run", str(run), "--image", str(photo)]) == 2
    assert "trained without photos" in capsys.readouterr().err


def test_speedrun_writes_a_report_and_a_second_start_changes_nothing(tmp_path, capsys):
    small = ["train.steps=3", "train.batch_size=4", "data.train_shapes=16", "sample.count=2"]
    small += ["data.test_shapes=8", "train.overfit_first=false", "train.autoencoder_steps=3"]
    assert main(["speedrun", "--size", "smoke", "--runs", str(tmp_path), *small]) == 0
    run = tmp_path / "speedrun-smoke"
    before = (run / "report.json").read_bytes()
    assert json.loads(before)["model"] == "m4"
    assert main(["speedrun", "--resume", str(run)]) == 0
    assert "already finished" in capsys.readouterr().out
    assert (run / "report.json").read_bytes() == before


def test_autoencoder_stage_stops_and_the_generator_stage_continues(config):
    runs = config.parent / "runs"
    assert main(["train", "autoencoder", "--config", str(config), "--runs", str(runs)]) == 0
    run = runs / "tiny"
    assert json.loads((run / "state.json").read_text())["state"] == "stopped"
    assert main(["train", "generator", "--resume", str(run)]) == 0
    assert json.loads((run / "state.json").read_text())["state"] == "done"


def test_a_staged_generator_stops_goes_on_and_shows_its_rough_shape(config, tmp_path, capsys):
    """Three stages from the command line. A second run takes the finished structure."""
    text = TINY + "[structure]\ngrid = 4\nlatent_grid = 2\nwidth = 48\nlayers = 1\nheads = 4\n"
    config.write_text(text, encoding="utf-8")
    runs = ["--config", str(config), "--runs", str(tmp_path / "runs")]
    names = ["data.source=painted_furniture", "autoencoder.name=materials"]
    names += ["generator.name=three_stage", "condition.image_encoder=scratch:tiny"]
    names += ["autoencoder.width=32", "train.autoencoder_steps=4"]
    assert main(["train", "structure_generator", *runs, *names]) == 0
    first = tmp_path / "runs/tiny"
    assert json.loads((first / "state.json").read_text())["state"] == "stopped"

    taken = [f"autoencoder.from_run={first}", f"structure.from_run={first}", "run.name=second"]
    assert main(["train", "generator", *runs, *names, *taken]) == 0
    second = tmp_path / "runs/second"
    assert "structure: taken from" in capsys.readouterr().out
    assert main(["sample", "--run", str(second), "--count", "2"]) == 0
    folder = second / "samples/seed-0"
    assert all((folder / f"{name}.png").exists() for name in ("rough", "shapes", "painted"))


def test_time_limit_then_resume(config, capsys):
    assert train(config, "train.max_minutes=0.0000001") == 1
    assert "Resume" in capsys.readouterr().err
    run = config.parent / "runs" / "tiny"
    assert main(["train", "generator", "--resume", str(run), "train.steps=9"]) == 2
    assert "cannot change while resuming" in capsys.readouterr().err
    assert main(["train", "generator", "--resume", str(run), "train.max_minutes=5"]) == 0
    assert "continuing from step 1" in capsys.readouterr().out


def test_the_same_command_starts_continues_and_reports(config, capsys):
    """One cell in a cloud notebook, started again after every lost session."""
    assert train(config, "--continue", "--stop-after", "0.0000001") == 1
    said = capsys.readouterr()
    assert "Starting a new one" in said.out and "--continue" in said.err
    assert train(config, "--continue", "train.max_minutes=30") == 0
    said = capsys.readouterr().out
    assert "Continuing" in said and "continuing from step 1 of 4" in said
    run = config.parent / "runs" / "tiny"
    assert json.loads((run / "state.json").read_text())["state"] == "done"
    assert not list(run.glob("checkpoints/*.previous.*"))
    assert train(config, "--continue") == 0
    assert "already finished" in capsys.readouterr().out
    assert [p.name for p in run.parent.iterdir()] == ["tiny"]


def test_prepared_data_gives_the_same_model(config, capsys, monkeypatch):
    """The slow work can happen before a graphics card is there."""
    with open(config, "a", encoding="utf-8") as file:
        file.write('[condition]\nimage_encoder = "scratch:tiny"\n')
    photo = ("data.source=toy_furniture", "autoencoder.name=vecset", "generator.name=photo_flow")
    assert train(config, *photo) == 0
    assert train(config, "--prepare-only", *photo) == 0
    runs = config.parent / "runs"
    files = {p.stem for p in runs.glob("prepared/*/*.safetensors")}
    assert files == {"train-shapes", "train-photos", "test-shapes", "test-photos"}
    assert "without --prepare-only" in capsys.readouterr().out

    def no_need(*_):
        raise AssertionError("this data was prepared")

    monkeypatch.setattr("flow3d.simple.toy_furniture.ToyFurniture.items", no_need)
    monkeypatch.setattr("flow3d.models.image_guidance.photos_of", no_need)
    assert train(config, *photo) == 0
    first, second = (
        load_file(runs / name / "checkpoints/generator.safetensors") for name in ("tiny", "tiny-2")
    )
    assert all(torch.equal(first[k], second[k]) for k in first)


def test_half_a_file_is_made_again_and_fast_data_is_not_saved(config, capsys):
    toys = "data.source=toy_furniture"
    assert train(config, "--prepare-only", toys) == 0
    path = next((config.parent / "runs").glob("prepared/*/train-shapes.safetensors"))
    path.write_bytes(path.read_bytes()[:100])
    assert train(config, toys) == 0
    assert "cannot be read" in capsys.readouterr().out
    assert train(config, "--prepare-only", toys) == 0
    assert path.stat().st_size > 100
    assert train(config, "--prepare-only") == 0  # formulas
    assert "Nothing to prepare" in capsys.readouterr().out


def test_other_settings_start_their_own_run(config):
    assert train(config, "--continue") == 0
    assert train(config, "--continue", "train.steps=3") == 0
    assert sorted(p.name for p in (config.parent / "runs").iterdir()) == ["tiny", "tiny-2"]


@pytest.mark.parametrize(
    ("command", "text"),
    [
        (["train", "generator"], "--config"),
        (["train", "generator", "--config", "no.toml"], "no such settings file"),
        (["train", "generator", "--resume", "nowhere"], "not a run folder"),
        (["sample", "--run", "nowhere"], "not a run folder"),
        (["view", "nothing.glb"], "no such file"),
        (["speedrun", "--add", "wheels"], "--add knows"),
        (["speedrun", "--size", "baseline", "--device", "cpu"], "data.pack"),
        (["milestone", "m1", "--continue", "--resume", "x"], "not both"),
        (["milestone", "m1", "--stop-after", "0"], "more than 0"),
        (["eval", "--run", "nowhere"], "not a run folder"),
        (["demo", "--run", "nowhere"], "not a run folder"),
        (["train", "distill"], "--teacher"),
        (["train", "distill", "--teacher", "nowhere"], "not a run folder"),
        (["train", "finetune"], "--base"),
        (["train", "finetune", "--base", "nowhere"], "not a run folder"),
        (["train", "finetune", "--base", "triposg"], "settings file"),
        (["submit"], "required"),
        (["submit", "nowhere/report.json"], "no such file"),
        (["plan"], "required"),
        (["plan", "--gpu", "abacus", "--usd", "9", "--objects", "9"], "Known cards"),
        (["plan", "--gpu", "A100", "--usd", "0", "--objects", "9"], "more than 0"),
        (["export", "--run", "nowhere"], "not a run folder"),
        (["jump"], "invalid choice"),
    ],
)
def test_wrong_commands_exit_with_2(command, text, capsys):
    assert main(command) == 2
    assert text in capsys.readouterr().err


def test_wrong_setting_gets_a_suggestion(config, capsys):
    assert train(config, "train.batchsize=8") == 2
    assert "batch_size" in capsys.readouterr().err
    assert train(config, "generator.name=few_step") == 2
    assert "--teacher" in capsys.readouterr().err
    assert train(config, "generator.name=lora_flow") == 2
    assert "--base" in capsys.readouterr().err


def test_long_run_without_yes_leaves_no_folder(config, monkeypatch, capsys):
    from flow3d.core.pipeline import Pipeline

    monkeypatch.setattr(Pipeline, "estimate", lambda self: Estimate(600, 1, 0.01))
    monkeypatch.setattr("sys.stdin", open(config, encoding="utf-8"))
    assert train(config) == 2
    assert "--yes" in capsys.readouterr().err
    assert not (config.parent / "runs").exists()


@pytest.mark.parametrize("problem", [MemoryError(), RuntimeError("MPS backend out of memory")])
def test_out_of_memory_lists_fixes(config, monkeypatch, capsys, problem):
    from flow3d.core.pipeline import Pipeline

    def fail(self):
        raise problem

    monkeypatch.setattr(Pipeline, "estimate", fail)
    assert train(config) == 4
    assert "train.batch_size" in capsys.readouterr().err


def test_doctor(capsys):
    assert main(["doctor"]) == 0
    assert "Suggested track" in capsys.readouterr().out


def test_track_suggestions():
    assert suggest_track([])[0] == "laptop"
    assert suggest_track([11.8])[0] == "laptop"
    assert suggest_track([25.4])[0] == "single_gpu"
    assert suggest_track([79.6] * 8)[0] == "scale_up"


@pytest.mark.parametrize("ending", [".glb", ".obj", ".ply"])
def test_page_needs_no_internet(tmp_path, ending):
    source = write_mesh(tmp_path / f"l{ending}", l_shape_mesh())
    assert main(["view", str(source), "--no-open"]) == 0
    page = source.with_suffix(".html").read_text(encoding="utf-8")
    markup = page.split("<script>")[0]
    assert "data:model/gltf-binary;base64," in markup and "data:image/png;base64," in markup
    assert "http" not in markup and page.count("</script>") == 1


def test_plan_prints_a_size_and_a_cost(capsys):
    """The example of the lesson, and a real price."""
    assert main(["plan", "--gpu", "4090", "--usd", "100", "--objects", "20000"]) == 0
    text = capsys.readouterr().out
    assert "build" in text and "generator.width=768" in text and "US$" in text
    more = ["--objects", "300", "--usd-per-hour", "2"]
    assert main(["plan", "--gpu", "RTX 3090", "--hours", "48", *more]) == 0
    text = capsys.readouterr().out
    assert "fine-tune" in text and "US$2.00 per hour" in text


def test_every_promised_command_exists_or_names_its_chapter():
    contract = {"doctor", "fetch", "data", "milestone", "train", "sample", "export", "view"}
    contract |= {"eval", "bench", "plan", "demo", "speedrun", "submit"}
    assert set(COMMANDS) | set(COMING) == contract
    assert not set(COMMANDS) & set(COMING)
