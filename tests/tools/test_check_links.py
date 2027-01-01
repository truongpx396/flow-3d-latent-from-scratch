"""Links to files, headings and web pages. No internet: the asking function is replaced."""

import urllib.error
from pathlib import Path

import check_links as check

ROOT = Path(__file__).resolve().parents[2]
OWN = "https://github.com/truongpx396/flow-3d-latent-from-scratch/blob/main"


def make(tmp_path, text, name="docs/a.md"):
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_links_are_found_but_not_in_code():
    text = 'A [b](c.md "title") ![d](e.png) <https://f.org> `[x](no.md)`\n```\n[y](no.md)\n```\n'
    assert check.links(text) == ["c.md", "e.png", "https://f.org"]
    assert check.links("[ch01] x\n\n[ch01]: https://f.org/1\n") == ["https://f.org/1"]
    assert check.links("[w](https://e.org/a_(b))") == ["https://e.org/a_(b)"]


def test_headings_are_named_like_on_github():
    names = check.anchors('# A `b` & C!\n## Same\n## Same\n### [Link](x.md) 3D\n<a id="own"></a>')
    assert names == {"a-b--c", "same", "same-1", "link-3d", "own"}


def test_missing_files_and_headings_are_reported(tmp_path):
    make(tmp_path, "# Top\n", "docs/b.md")
    good = f"[1](b.md#top) [2](#a) [3](../docs/b.md) [4]({OWN}/docs/b.md#top)\n"
    page = make(tmp_path, f"# A\n{good}")
    assert check.problems(tmp_path) == []
    page.write_text(f"[1](b.md#no) [2](c.md) [3]({OWN}/no.md)", encoding="utf-8")
    found = check.problems(tmp_path)
    assert len(found) == 3
    assert "leads to no heading of docs/b.md" in found[0] and "leads to no file" in found[1]


def test_a_link_to_a_lesson_page_of_the_website(tmp_path):
    make(tmp_path, "# T\n", "chapters/ch01_x/README.md")
    make(tmp_path, "shape", "chapters/ch01_x/expected/images/best.glb")
    make(tmp_path, "[a](chapters/ch01_x.md) [b](chapters/ch01_x/best.glb)")
    assert check.problems(tmp_path) == []
    make(tmp_path, "[a](chapters/ch02_y.md) [b](chapters/ch01_x/no.glb)")
    assert len(check.problems(tmp_path)) == 2


def test_pages_of_the_website_need_full_addresses_for_other_files(tmp_path):
    make(tmp_path, "# T\n", "README.md")
    make(tmp_path, f"[a](../README.md) [b]({OWN}/README.md)")
    found = check.problems(tmp_path)
    assert len(found) == 1 and "write the full GitHub address" in found[0]


def test_a_generated_page_names_the_file_to_change(tmp_path):
    make(tmp_path, "# %%\n", "chapters/ch01_x/main.py")
    make(tmp_path, "[a](no.md)", "chapters/ch01_x/README.md")
    assert "change main.py" in check.problems(tmp_path)[0]


def test_tools_and_data_need_a_license():
    row = "| Job | Tool |{}\n|---|---|{}\n| Cut | [x](https://x.org) |{}\n"
    assert (
        "add a License column" in check.check_resources("## 6. Tools\n" + row.format("", "", ""))[0]
    )
    with_column = "## 6. Tools\n" + row.format(" License |", "---|", " {} |")
    assert "state the license" in check.check_resources(with_column.format(""))[0]
    assert check.check_resources(with_column.format("MIT")) == []
    assert check.check_resources("## 7. Cost\n" + row.format("", "", "")) == []


def test_web_pages_are_asked_once_and_ours_never(tmp_path):
    text = f"[a](https://a.org/x#1) [b](https://a.org/x#2) [c]({OWN}/docs/a.md) http://localhost:1"
    make(tmp_path, text)
    make(tmp_path, "[a](https://a.org/x)", "docs/b.md")
    used = check.web_links(tmp_path)
    assert used.keys() == {"https://a.org/x"} and set(used["https://a.org/x"]) == {
        "docs/a.md",
        "docs/b.md",
    }
    answers = check.check_online(list(used), lambda url: (check.GONE, "404"), pause=0)
    assert answers == {"https://a.org/x": (check.GONE, "404")}


def test_only_a_clear_answer_counts_as_gone(monkeypatch):
    monkeypatch.setattr(check.time, "sleep", lambda s: None)

    def answer(error):
        def opened(request, timeout):
            raise error

        monkeypatch.setattr(check.urllib.request, "urlopen", opened)
        return check.ask("https://a.org")[0]

    def status(code):
        return answer(urllib.error.HTTPError("https://a.org", code, "", {}, None))

    assert status(404) == status(410) == check.GONE
    assert status(403) == status(429) == status(503) == check.UNCLEAR
    assert answer(TimeoutError("slow")) == check.UNCLEAR
    assert answer(urllib.error.URLError("[Errno 8] nodename nor servname provided")) == check.GONE


def test_the_command_fails_for_a_page_that_is_gone(tmp_path, monkeypatch, capsys):
    make(tmp_path, "[a](https://a.org) [b](https://b.org)")
    answers = {"https://a.org": (check.GONE, "404"), "https://b.org": (check.UNCLEAR, "403")}
    monkeypatch.setattr(check, "check_online", lambda urls: answers)
    assert check.main(["--root", str(tmp_path)]) == 0
    assert check.main(["--root", str(tmp_path), "--online"]) == 3
    said = capsys.readouterr().out
    assert "gone: https://a.org (404), used in docs/a.md" in said
    assert "open it yourself: https://b.org" in said


def test_the_project_has_no_broken_local_links():
    assert check.problems(ROOT) == []
