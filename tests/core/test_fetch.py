"""Downloads: facts first, continue after a break, and never keep a wrong file."""

import argparse
import hashlib
import http.server
import re
import threading

import pytest

from flow3d.cli import fetch
from flow3d.core.settings import SettingsError

CONTENT = bytes(range(256)) * 400


@pytest.fixture
def server():
    """A web server on this computer that can also send the rest of a file."""
    asked = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            asked.append(self.headers.get("Range"))
            found = re.match(r"bytes=(\d+)-", self.headers.get("Range") or "")
            start = int(found.group(1)) if found else 0
            self.send_response(206 if found else 200)
            self.end_headers()
            self.wfile.write(CONTENT[start:])

        def log_message(self, *args):
            pass

    web = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=web.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{web.server_port}", asked
    web.shutdown()


def entry(base="http://x", **changes):
    good = {
        "id": "ch11/test",
        "kind": "checkpoint",
        "made_by": "ch11",
        "summary": "A test",
        "license": "Apache-2.0",
        "commercial_use": True,
        "data_card": "formula-shapes",
        "url": f"{base}@0123abc",
        "files": [
            {
                "name": "model.safetensors",
                "sha256": hashlib.sha256(CONTENT).hexdigest(),
                "bytes": len(CONTENT),
            }
        ],
    }
    return {**good, **changes}


def manifest(tmp_path, e):
    f = e["files"][0]
    lines = [f'{k} = "{v}"' for k, v in e.items() if isinstance(v, str)]
    lines.append(f"commercial_use = {str(e['commercial_use']).lower()}")
    lines.append(
        f'files = [{{ name = "{f["name"]}", sha256 = "{f["sha256"]}", bytes = {f["bytes"]} }}]'
    )
    path = tmp_path / "manifest.toml"
    path.write_text("[[artifact]]\n" + "\n".join(lines), encoding="utf-8")
    return path


def options(tmp_path, **changes):
    values = {"id": "ch11/test", "to": tmp_path / "d", "yes": False, **changes}
    return argparse.Namespace(**values)


def test_facts_are_shown_before_the_question(server, tmp_path, capsys):
    seen = []

    def no(question):
        seen.append(capsys.readouterr().out)
        return "n"

    path = manifest(tmp_path, entry(server[0]))
    assert fetch.run(options(tmp_path), path, ask=no) == 0
    assert "0.1 MB" in seen[0] and "Apache-2.0" in seen[0] and server[0] in seen[0]
    assert not (tmp_path / "d").exists() and server[1] == []


def test_download_continues_after_a_break(server, tmp_path):
    folder = tmp_path / "d" / "ch11-test"
    folder.mkdir(parents=True)
    (folder / "model.safetensors.part").write_bytes(CONTENT[:1000])
    path = manifest(tmp_path, entry(server[0]))
    assert fetch.run(options(tmp_path, yes=True), path) == 0
    assert (folder / "model.safetensors").read_bytes() == CONTENT
    assert server[1] == ["bytes=1000-"]
    assert fetch.run(options(tmp_path, yes=True), path) == 0
    assert len(server[1]) == 1, "a file that is already there is not downloaded again"


def test_wrong_file_is_deleted(server, tmp_path):
    bad = entry(server[0])
    bad["files"][0]["sha256"] = "0" * 64
    with pytest.raises(fetch.WrongHash):
        fetch.run(options(tmp_path, yes=True), manifest(tmp_path, bad))
    assert not list((tmp_path / "d").rglob("*.*"))


def test_unknown_name(tmp_path):
    with pytest.raises(SettingsError, match="unknown download"):
        fetch.run(options(tmp_path, id="nope"), manifest(tmp_path, entry()))


FILE = {"sha256": "0" * 64, "bytes": 5}


@pytest.mark.parametrize(
    ("changes", "text"),
    [
        ({"url": "hf://a/b@main"}, "exact revision"),
        ({"commercial_use": False}, "commercial"),
        ({"kind": "zip"}, "kind"),
        ({"files": [{**FILE, "name": "model.pt"}]}, "safetensors"),
        ({"files": [{**FILE, "name": "../x.safetensors"}]}, "inside its own folder"),
        ({"files": [{"name": "m.safetensors"}]}, "sha256"),
        ({"kind": "data"}, "CREDITS.csv"),
    ],
)
def test_manifest_rules(changes, text):
    assert fetch.check_entry(entry()) == []
    assert any(text in p for p in fetch.check_entry(entry(**changes)))


def test_hugging_face_address():
    url = fetch.file_url("hf://org/repo@0123abc", "m.safetensors")
    assert url == "https://huggingface.co/org/repo/resolve/0123abc/m.safetensors"
