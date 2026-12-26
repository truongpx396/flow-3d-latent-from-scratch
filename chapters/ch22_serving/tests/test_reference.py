"""Memory, warnings, and a page that only this computer can reach."""

import base64
import io
import json
import socket
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from flow3d.core.pipeline import Pipeline, open_run
from flow3d.core.runs import RunFolder
from flow3d.core.settings import SettingsError, from_dict
from flow3d.serve.demo import LARGEST, Maker, make_server, read_photo
from flow3d.serve.memory import make_shapes, park, visit, weight_bytes

TINY = {
    "run": {"name": "tiny", "seed": 0},
    "data": {"source": "toy_furniture", "grid": 16, "train_shapes": 24, "test_shapes": 8},
    "autoencoder": {"name": "vecset", "latent_tokens": 8, "latent_channels": 4, "width": 32,
                    "layers": 1, "points": 64},
    "generator": {"name": "photo_flow", "width": 32, "layers": 1, "heads": 2,
                  "predict": "velocity"},
    "condition": {"image_encoder": "scratch:tiny"},
    "train": {"steps": 60, "batch_size": 8, "overfit_first": False},
    "optim": {"lr": 5e-3},
    "sample": {"steps": 3, "count": 4},
}  # fmt: skip


def picture(kind="PNG", size=(200, 160), **how) -> bytes:
    """A dark box on an even background, as a picture file."""
    pixels = np.full((size[1], size[0], 3), 235, dtype=np.uint8)
    pixels[size[1] // 4 : -size[1] // 4, size[0] // 4 : -size[0] // 4] = (90, 60, 40)
    file = io.BytesIO()
    Image.fromarray(pixels).save(file, kind, **how)
    return file.getvalue()


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    folder = RunFolder.create(from_dict(TINY), tmp_path_factory.mktemp("runs"))
    Pipeline(folder, say=lambda text: None).run()
    return open_run(folder.path)


@pytest.fixture(scope="module")
def maker(run):
    return Maker(run)


@pytest.fixture
def server(maker):
    server = make_server(maker)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def ask(server, path="/", data=None, **headers):
    """One request. Returns the code and the answer."""
    address = f"http://127.0.0.1:{server.server_port}{path}"
    request = urllib.request.Request(address, data, headers)
    try:
        with urllib.request.urlopen(request, timeout=60) as answer:
            return answer.status, answer.read()
    except urllib.error.HTTPError as problem:
        return problem.code, problem.read()


# ---------------------------------------------------------------------------------- memory


def test_the_example_from_the_paper():
    with torch.device("meta"):
        parts = [torch.nn.Linear(1000, n * 1000, bias=False) for n in (22, 60, 30)]
    assert sum(weight_bytes(p) for p in parts) == 448_000_000
    assert sum(weight_bytes(p.half()) for p in parts) == 224_000_000
    assert max(weight_bytes(p) for p in parts) == 120_000_000


def test_a_visitor_always_goes_home(monkeypatch):
    network, moves = torch.nn.Linear(4, 4), []
    monkeypatch.setattr(network, "to", moves.append)
    with pytest.raises(KeyError), visit(network, "mps"):
        raise KeyError
    assert moves == ["mps", "cpu"]


def test_only_one_network_is_loaded_at_a_time(run, monkeypatch):
    """Follow every move. The two networks must never be out at the same time."""
    out, most, names = set(), [], {id(run.generator): "generator", id(run.autoencoder): "coder"}
    move = torch.nn.Module.to

    def watched(self, place):
        if id(self) in names:
            coming = str(place) != "cpu"
            (out.add if coming else out.discard)(names[id(self)])
            most.append(set(out))
        return move(self, "cpu")

    monkeypatch.setattr(torch.nn.Module, "to", watched)
    monkeypatch.setattr(run, "device", "mps")
    monkeypatch.setattr(run, "new_latent", lambda *a: sorted(out))
    monkeypatch.setattr(run, "unpack", lambda latent: (latent, sorted(out)))
    assert make_shapes(run, 0, None, small=True) == (["generator"], ["coder"])
    assert max(map(len, most)) == 1 and not out


def test_both_ways_make_the_same_shapes(run):
    photos = run.photos("test")[:2, 0]
    normal = make_shapes(run, 3, photos, 2)
    park(run)
    assert torch.equal(normal.values, make_shapes(run, 3, photos, 2, small=True).values)
    assert torch.equal(normal.values, run.sample(3, 2, photos)[0].values)


# ---------------------------------------------------------------------------------- photos


@pytest.mark.parametrize("kind", ["PNG", "JPEG", "WEBP"])
def test_photos_of_all_kinds(kind):
    cut = read_photo(picture(kind))
    assert cut.shape == (160, 200, 4)
    assert 0.2 < cut[..., 3].mean() < 0.3  # the box covers a quarter


def test_large_photos_are_made_smaller():
    assert max(read_photo(picture("JPEG", (3000, 2000))).shape) == 1024


def test_bad_photos_get_a_clear_answer(maker):
    for data in (b"hello", b"", picture()[:200]):
        with pytest.raises(ValueError, match="not a picture"):
            read_photo(data)
    with pytest.raises(ValueError, match="too many pixels"):
        read_photo(picture(size=(10_000, 6_001)))
    even = io.BytesIO()
    Image.new("RGB", (64, 64), (200, 200, 200)).save(even, "PNG")
    with pytest.raises(ValueError, match="no object"):
        maker(even.getvalue())


def test_a_model_without_photos_cannot_be_served(run, monkeypatch):
    monkeypatch.setattr(run.settings.condition, "image_encoder", "none")
    with pytest.raises(SettingsError, match="cannot follow photos"):
        Maker(run)


def test_the_file_says_that_it_was_generated(maker):
    made = maker(picture())
    length = int.from_bytes(made["file"][12:16], "little")
    asset = json.loads(made["file"][20 : 20 + length])["asset"]
    assert asset["extras"]["generated"] is True and made["name"].startswith("generated")


def test_no_photo_stays_on_the_disk(maker, monkeypatch, tmp_path):
    """Look at every file that is opened for writing while a photo is used."""
    import builtins

    written, original = [], builtins.open

    def watched(file, mode="r", *more, **named):
        if set(mode) & set("wax+"):
            written.append(str(file))
        return original(file, mode, *more, **named)

    monkeypatch.setattr(builtins, "open", watched)
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    before = {p for p in maker.run.folder.path.rglob("*")}
    write_bytes = Path.write_bytes
    monkeypatch.setattr(Path, "write_bytes",
                        lambda self, data: (written.append(str(self)), write_bytes(self, data))[1])  # fmt: skip
    maker(picture())
    assert {Path(p).name for p in written} <= {"shape.glb"}
    assert not list(tmp_path.iterdir()), "the temporary folder must be empty again"
    assert {p for p in maker.run.folder.path.rglob("*")} == before


# ---------------------------------------------------------------------------------- warnings


def test_the_limits_let_good_photos_pass(maker):
    facts, photos = maker.unusual.facts, maker.run.photos("test")[:, 0]
    assert maker.unusual.before(photos).float().mean() <= 0.13  # 1 of 8
    assert facts["known"].shape[0] == 24 * 4


def test_limits_are_measured_only_once(maker, monkeypatch):
    from flow3d.serve.unusual import Unusual

    monkeypatch.setattr(Unusual, "measure", lambda self: pytest.fail("measured again"))
    again = Unusual(maker.run)
    assert torch.equal(again.facts["limits"], maker.unusual.facts["limits"])


@pytest.mark.parametrize("before, after", [(True, False), (False, True), (False, False)])
def test_each_check_can_warn(maker, monkeypatch, before, after):
    monkeypatch.setattr(maker.unusual, "before", lambda condition: torch.tensor([before]))
    monkeypatch.setattr(maker.unusual, "after", lambda grid, photo: after)
    warning = maker(picture())["warning"]
    assert bool(warning) == (before or after)
    assert not warning or "chair" in warning, "a warning names what the model knows"


# ---------------------------------------------------------------------------------- the page


def test_the_page_works_from_photo_to_file(server):
    code, page = ask(server)
    assert code == 200 and b"stays on this computer" in page and b"https://" not in page
    assert "chair" in json.loads(ask(server, "/facts")[1])["kinds"]
    assert len(ask(server, "/viewer.js")[1]) > 100_000
    code, answer = ask(server, "/make?seed=2", picture())
    made = json.loads(answer)
    assert code == 200 and base64.b64decode(made["file"])[:4] == b"glTF"
    assert made["name"] == "generated-2.glb" and made["triangles"] > 0


def test_wrong_requests_get_a_clear_answer(server):
    assert ask(server, "/make", b"hello") == (422, json.dumps(
        {"problem": "this file is not a picture that we can read"}).encode())  # fmt: skip
    assert ask(server, "/../state.json")[0] == 404
    assert ask(server, "/make", b"")[0] == 413
    with socket.create_connection(("127.0.0.1", server.server_port), timeout=10) as line:
        line.sendall(f"POST /make HTTP/1.1\r\nHost: 127.0.0.1:{server.server_port}\r\n"
                     f"Content-Length: {LARGEST + 1}\r\n\r\n".encode())  # fmt: skip
        assert b" 413 " in line.recv(100), "refuse a large file before reading it"


def test_other_computers_and_pages_are_refused(server):
    assert server.server_address[0] == "127.0.0.1"
    port = server.server_port
    for headers in ({"Host": "evil.example"}, {"Origin": "https://evil.example"},
                    {"Host": f"192.168.1.5:{port}"}, {"Origin": "null"}):  # fmt: skip
        assert ask(server, "/", None, **headers)[0] == 403, headers
        assert ask(server, "/make", picture(), **headers)[0] == 403, headers
    ours = {"Host": f"localhost:{port}", "Origin": f"http://localhost:{port}"}
    assert ask(server, "/", None, **ours)[0] == 200
    with socket.socket() as probe:  # the address of this computer in its network
        try:
            probe.connect((socket.gethostbyname(socket.gethostname()), port))
        except OSError:
            return  # refused, as it should be
        assert probe.getpeername()[0].startswith("127."), "the network can reach the page"
